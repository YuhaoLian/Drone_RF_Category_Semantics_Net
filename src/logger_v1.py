import logging
import os

def setup_logs(save_dir, run_name):
    # initialize logger
    logger = logging.getLogger("MyNet")  ## 获取一个名为 “cdc” 的日志记录器对象。如果该记录器不存在，则创建它。
    logger.setLevel(logging.INFO) ## 设置日志记录器的级别为 INFO
    ## 日志级别从低到高依次为DEBUG、INFO、WARNING、ERROR、CRITICAL。例如，如果设置级别为INFO，那么只有INFO、WARNING、ERROR和CRITICAL级别的日志会被记录，DEBUG级别的日志会被忽略‌

    # create the logging file handler
    log_file = os.path.join(save_dir, run_name + ".log")
    fh = logging.FileHandler(log_file) ##创建一个文件处理器，用于将日志消息写入指定的日志文件。

    # create the logging console handler
    ch = logging.StreamHandler()  ##创建一个控制台处理器，用于将日志消息输出到控制台。

    # format
    formatter = logging.Formatter("%(asctime)s - %(message)s") ##创建一个日志格式对象，指定日志消息的格式为 “时间戳 - 消息内容”。
    fh.setFormatter(formatter)  ##将格式对象应用于文件处理器。

    # add handlers to logger object
    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger
