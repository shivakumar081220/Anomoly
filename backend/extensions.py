from concurrent.futures import ThreadPoolExecutor


ANALYSIS_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-analysis")
