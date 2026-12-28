import sys
import traceback
import logging
from typing import Optional


class CustomException(Exception):
    \"\"\"
    Custom exception class with detailed error information.
    \"\"\"

    def __init__(self, error: Exception, sys_module: sys):
        self.error = error
        self.sys_module = sys_module
        self.traceback_str = traceback.format_exc()
        self.error_message = self._generate_error_message()

        super().__init__(self.error_message)

    def _generate_error_message(self) -> str:
        \"\"\"Generate detailed error message with file, line, and context.\"\"\"
        if self.sys_module is None:
            return str(self.error)

        # Get the actual error location from traceback
        tb = self.sys_module.exc_info()[2]
        if tb is None:
            return str(self.error)

        # Walk to the last frame (where error actually occurred)
        while tb.tb_next:
            tb = tb.tb_next

        filename = tb.tb_frame.f_code.co_filename
        line_number = tb.tb_lineno
        function_name = tb.tb_frame.f_code.co_name

        return (
            f"Error in {filename}:{line_number} in {function_name}()\n"
            f"Exception: {type(self.error).__name__}: {str(self.error)}\n"
            f"Traceback:\n{self.traceback_str}"
        )

    def __str__(self) -> str:
        return self.error_message

    def __repr__(self) -> str:
        return f"CustomException({self.error_message})"


def handle_exception(exc_type, exc_value, exc_traceback):
    \"\"\"
    Global exception handler for unhandled exceptions.
    \"\"\"
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return

    error_msg = "".join(traceback.format_exception(exc_type, exc_value, exc_traceback))
    logging.critical(f"Unhandled exception:\n{error_msg}")


# Install global handler
sys.excepthook = handle_exception
