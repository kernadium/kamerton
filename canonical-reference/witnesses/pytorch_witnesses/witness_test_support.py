"""Small immutable helpers shared by PyTorch witness report tests."""


def forbidden_report_keys(value: object) -> set[str]:
    forbidden = {"accepted", "passed", "status", "verdict"}
    if type(value) is dict:
        return forbidden.intersection(value).union(
            *(forbidden_report_keys(item) for item in value.values())
        )
    if type(value) is list:
        return set().union(*(forbidden_report_keys(item) for item in value))
    return set()
