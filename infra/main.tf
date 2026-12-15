terraform {
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }
}

provider "aws" {
  region = var.region
}

variable "region" {
  default = "eu-north-1"
}

data "aws_caller_identity" "current" {}

locals {
  name   = "fraud-detection"
  bucket = "${local.name}-${data.aws_caller_identity.current.account_id}"
}

resource "aws_s3_bucket" "main" {
  bucket        = local.bucket
  force_destroy = true
}

resource "aws_ecr_repository" "lambda" {
  name         = local.name
  force_delete = true
}

resource "aws_kinesis_stream" "transactions" {
  name             = "${local.name}-transactions"
  shard_count      = 1
  retention_period = 24
}

resource "aws_cloudwatch_log_group" "lambda" {
  name              = "/aws/lambda/${local.name}"
  retention_in_days = 7
}

resource "aws_iam_role" "lambda" {
  name = "${local.name}-lambda"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy_attachment" "kinesis" {
  role       = aws_iam_role.lambda.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaKinesisExecutionRole"
}

resource "aws_iam_role_policy" "s3" {
  role = aws_iam_role.lambda.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { Effect = "Allow", Action = "s3:ListBucket", Resource = aws_s3_bucket.main.arn },
      { Effect = "Allow", Action = "s3:GetObject", Resource = "${aws_s3_bucket.main.arn}/champion/*" },
      { Effect = "Allow", Action = "s3:PutObject", Resource = "${aws_s3_bucket.main.arn}/predictions/*" },
    ]
  })
}

resource "aws_lambda_function" "scorer" {
  function_name = local.name
  role          = aws_iam_role.lambda.arn
  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.lambda.repository_url}:latest"
  architectures = ["arm64"]
  memory_size   = 2048
  timeout       = 120

  environment {
    variables = {
      MODEL_URI          = "s3://${aws_s3_bucket.main.bucket}/champion"
      PREDICTIONS_BUCKET = aws_s3_bucket.main.bucket
    }
  }

  depends_on = [aws_cloudwatch_log_group.lambda, aws_iam_role_policy_attachment.kinesis]
}

resource "aws_lambda_event_source_mapping" "kinesis" {
  event_source_arn                   = aws_kinesis_stream.transactions.arn
  function_name                      = aws_lambda_function.scorer.arn
  starting_position                  = "TRIM_HORIZON"
  batch_size                         = 500
  maximum_batching_window_in_seconds = 5
}

output "bucket" {
  value = aws_s3_bucket.main.bucket
}

output "ecr_repository_url" {
  value = aws_ecr_repository.lambda.repository_url
}