import pendulum
from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import dag
from dateutil.relativedelta import relativedelta


def months_before(date, months: int) -> str:
    return (date - relativedelta(months=months)).strftime("%Y-%m-%d")


@dag(
    schedule="@monthly",
    start_date=pendulum.datetime(2020, 7, 1, tz="UTC"),
    end_date=pendulum.datetime(2020, 12, 1, tz="UTC"),
    catchup=True,
    max_active_runs=1,
    user_defined_macros={"months_before": months_before},
    tags=["fraud-detection"],
)
def fraud_retraining():
    train = BashOperator(
        task_id="train",
        bash_command=(
            "/opt/fraud/.venv/bin/train"
            " --train-start {{ months_before(logical_date, 15) }}"
            " --val-start {{ months_before(logical_date, 3) }}"
            " --val-end {{ ds }}"
        ),
    )

    promote = BashOperator(
        task_id="promote",
        bash_command="/opt/fraud/.venv/bin/promote {{ ti.xcom_pull(task_ids='train') }}",
    )

    train >> promote


fraud_retraining()