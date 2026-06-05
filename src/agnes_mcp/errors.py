class AgnesError(Exception):
    pass


class ConfigError(AgnesError):
    pass


class APIError(AgnesError):
    def __init__(
        self, message: str, status_code: int, response_body: str
    ) -> None:
        self.status_code = status_code
        self.response_body = response_body
        super().__init__(message)


class TaskNotFoundError(AgnesError):
    pass


class ValidationError(AgnesError):
    pass


class TimeoutError(AgnesError):
    pass
