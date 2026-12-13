"""Native typed refusal binding for the sole family producer-record reader."""

from kamerton_python_shared.producer_records.reader import ProducerRecordReader

from ._ordinary_errors import OrdinaryRequestError as ForwardRequestError

_reader = ProducerRecordReader(ForwardRequestError)
