"""
Logger Module
Configures structured logging for the RAG system
"""

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Optional
import json
from datetime import datetime


class JSONFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging"""
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON"""
        log_data = {
            'timestamp': datetime.utcnow().isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno,
            'process_id': record.process,
            'thread_id': record.thread,
        }
        
        if record.exc_info:
            log_data['exception'] = self.formatException(record.exc_info)
        
        if hasattr(record, 'user_id'):
            log_data['user_id'] = record.user_id
        
        if hasattr(record, 'request_id'):
            log_data['request_id'] = record.request_id
        
        return json.dumps(log_data)


class ColoredFormatter(logging.Formatter):
    """Custom formatter with colored output for console"""
    
    COLORS = {
        'DEBUG': '\033[36m',      # Cyan
        'INFO': '\033[32m',       # Green
        'WARNING': '\033[33m',    # Yellow
        'ERROR': '\033[31m',      # Red
        'CRITICAL': '\033[35m',   # Magenta
    }
    RESET = '\033[0m'
    
    def format(self, record: logging.LogRecord) -> str:
        """Format with color codes"""
        log_color = self.COLORS.get(record.levelname, self.RESET)
        
        record.levelname = f"{log_color}{record.levelname}{self.RESET}"
        record.name = f"{log_color}{record.name}{self.RESET}"
        
        return super().format(record)


class ContextFilter(logging.Filter):
    """Filter for adding contextual information"""
    
    def __init__(self, user_id: Optional[str] = None, request_id: Optional[str] = None):
        super().__init__()
        self.user_id = user_id
        self.request_id = request_id
    
    def filter(self, record: logging.LogRecord) -> bool:
        """Add context to log record"""
        if self.user_id:
            record.user_id = self.user_id
        if self.request_id:
            record.request_id = self.request_id
        return True


def setup_logger(
    name: str,
    log_level: str = "INFO",
    log_file: Optional[str] = None,
    log_format: str = "standard",
    enable_json: bool = False,
    max_bytes: int = 10485760,
    backup_count: int = 5
) -> logging.Logger:
    """
    Setup logger with file and console handlers
    
    Args:
        name: Logger name
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Path to log file
        log_format: Format type (standard, detailed, minimal)
        enable_json: Whether to use JSON formatting
        max_bytes: Max log file size in bytes
        backup_count: Number of backup log files
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, log_level.upper()))
    
    if logger.handlers:
        return logger
    
    formatter = _get_formatter(log_format, enable_json)
    
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, log_level.upper()))
    
    if enable_json:
        console_handler.setFormatter(JSONFormatter())
    else:
        console_handler.setFormatter(ColoredFormatter(
            fmt=_get_format_string(log_format)
        ))
    
    logger.addHandler(console_handler)
    
    if log_file:
        _setup_file_handler(
            logger,
            log_file,
            log_level,
            formatter,
            max_bytes,
            backup_count,
            enable_json
        )
    
    return logger


def _get_formatter(log_format: str, enable_json: bool) -> logging.Formatter:
    """Get formatter based on format type"""
    if enable_json:
        return JSONFormatter()
    
    format_string = _get_format_string(log_format)
    return logging.Formatter(format_string)


def _get_format_string(log_format: str) -> str:
    """Get format string based on type"""
    formats = {
        'standard': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        'detailed': '%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(funcName)s() - %(message)s',
        'minimal': '%(levelname)s - %(message)s',
        'development': '%(asctime)s - %(name)s - %(levelname)s - %(message)s [%(filename)s:%(lineno)d]'
    }
    return formats.get(log_format, formats['standard'])


def _setup_file_handler(
    logger: logging.Logger,
    log_file: str,
    log_level: str,
    formatter: logging.Formatter,
    max_bytes: int,
    backup_count: int,
    enable_json: bool
) -> None:
    """Setup file handler with rotation"""
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    file_handler = logging.handlers.RotatingFileHandler(
        log_file,
        maxBytes=max_bytes,
        backupCount=backup_count
    )
    file_handler.setLevel(getattr(logging, log_level.upper()))
    
    if enable_json:
        file_handler.setFormatter(JSONFormatter())
    else:
        file_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)


def setup_module_loggers(
    module_names: list,
    log_level: str = "INFO",
    log_dir: str = "logs"
) -> dict:
    """
    Setup multiple module loggers
    
    Args:
        module_names: List of module names
        log_level: Default log level
        log_dir: Directory for log files
        
    Returns:
        Dictionary of configured loggers
    """
    loggers = {}
    
    for module_name in module_names:
        log_file = f"{log_dir}/{module_name}.log"
        loggers[module_name] = setup_logger(
            module_name,
            log_level=log_level,
            log_file=log_file,
            log_format="detailed"
        )
    
    return loggers


def get_logger(name: str) -> logging.Logger:
    """Get logger instance"""
    return logging.getLogger(name)


class LoggerConfig:
    """Logger configuration class"""
    
    def __init__(
        self,
        log_level: str = "INFO",
        log_file: Optional[str] = None,
        log_format: str = "standard",
        enable_json: bool = False,
        max_file_size: int = 10485760,
        backup_count: int = 5,
        enable_console: bool = True,
        console_level: Optional[str] = None
    ):
        self.log_level = log_level
        self.log_file = log_file
        self.log_format = log_format
        self.enable_json = enable_json
        self.max_file_size = max_file_size
        self.backup_count = backup_count
        self.enable_console = enable_console
        self.console_level = console_level or log_level
    
    def apply(self, logger: logging.Logger) -> logging.Logger:
        """Apply configuration to logger"""
        logger.setLevel(getattr(logging, self.log_level.upper()))
        
        logger.handlers.clear()
        
        if self.enable_console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(getattr(logging, self.console_level.upper()))
            
            if self.enable_json:
                console_handler.setFormatter(JSONFormatter())
            else:
                console_handler.setFormatter(ColoredFormatter(
                    fmt=_get_format_string(self.log_format)
                ))
            
            logger.addHandler(console_handler)
        
        if self.log_file:
            formatter = _get_formatter(self.log_format, self.enable_json)
            _setup_file_handler(
                logger,
                self.log_file,
                self.log_level,
                formatter,
                self.max_file_size,
                self.backup_count,
                self.enable_json
            )
        
        return logger


class PerformanceLogger:
    """Logger for performance metrics"""
    
    def __init__(self, name: str = "performance"):
        self.logger = logging.getLogger(name)
        self.metrics = {}
    
    def log_execution_time(
        self,
        operation: str,
        duration: float,
        success: bool = True
    ) -> None:
        """Log operation execution time"""
        status = "SUCCESS" if success else "FAILED"
        self.logger.info(
            f"Operation: {operation} | Duration: {duration:.3f}s | Status: {status}"
        )
        
        if operation not in self.metrics:
            self.metrics[operation] = []
        
        self.metrics[operation].append(duration)
    
    def log_api_call(
        self,
        api_name: str,
        tokens_used: int,
        duration: float
    ) -> None:
        """Log API call metrics"""
        self.logger.info(
            f"API: {api_name} | Tokens: {tokens_used} | Duration: {duration:.3f}s"
        )
    
    def get_metrics_summary(self) -> dict:
        """Get metrics summary"""
        summary = {}
        
        for operation, durations in self.metrics.items():
            summary[operation] = {
                'count': len(durations),
                'total': sum(durations),
                'average': sum(durations) / len(durations),
                'min': min(durations),
                'max': max(durations)
            }
        
        return summary
    
    def log_summary(self) -> None:
        """Log metrics summary"""
        summary = self.get_metrics_summary()
        
        for operation, metrics in summary.items():
            self.logger.info(
                f"Summary - {operation}: "
                f"Count={metrics['count']}, "
                f"Avg={metrics['average']:.3f}s, "
                f"Min={metrics['min']:.3f}s, "
                f"Max={metrics['max']:.3f}s"
            )


class ErrorLogger:
    """Logger for error tracking"""
    
    def __init__(self, name: str = "errors"):
        self.logger = logging.getLogger(name)
        self.error_counts = {}
    
    def log_error(
        self,
        error_type: str,
        error_message: str,
        context: Optional[dict] = None,
        exc_info: bool = False
    ) -> None:
        """Log error with context"""
        if error_type not in self.error_counts:
            self.error_counts[error_type] = 0
        
        self.error_counts[error_type] += 1
        
        log_message = f"Error Type: {error_type} | Message: {error_message}"
        
        if context:
            log_message += f" | Context: {context}"
        
        self.logger.error(log_message, exc_info=exc_info)
    
    def log_warning(
        self,
        warning_type: str,
        warning_message: str,
        context: Optional[dict] = None
    ) -> None:
        """Log warning"""
        log_message = f"Warning Type: {warning_type} | Message: {warning_message}"
        
        if context:
            log_message += f" | Context: {context}"
        
        self.logger.warning(log_message)
    
    def get_error_report(self) -> dict:
        """Get error report"""
        return self.error_counts.copy()
    
    def log_error_report(self) -> None:
        """Log error report summary"""
        if not self.error_counts:
            self.logger.info("No errors logged")
            return
        
        for error_type, count in sorted(
            self.error_counts.items(),
            key=lambda x: x[1],
            reverse=True
        ):
            self.logger.info(f"Error Type: {error_type} | Count: {count}")


def configure_logging_from_config(config: dict) -> None:
    """Configure logging from configuration dictionary"""
    logging_config = config.get('logging', {})
    
    log_level = logging_config.get('level', 'INFO')
    log_file = logging_config.get('log_file', 'logs/rag_app.log')
    log_format = logging_config.get('format', 'standard')
    max_file_size = logging_config.get('max_file_size', 10485760)
    backup_count = logging_config.get('backup_count', 5)
    
    setup_logger(
        'src',
        log_level=log_level,
        log_file=log_file,
        log_format=log_format,
        max_bytes=max_file_size,
        backup_count=backup_count
    )
    
    logger = logging.getLogger('src')
    logger.info("Logging configured from config file")


def disable_verbose_logging(module_names: list) -> None:
    """Disable verbose logging for specific modules"""
    for module_name in module_names:
        logging.getLogger(module_name).setLevel(logging.WARNING)


def enable_debug_logging(module_names: list) -> None:
    """Enable debug logging for specific modules"""
    for module_name in module_names:
        logging.getLogger(module_name).setLevel(logging.DEBUG)