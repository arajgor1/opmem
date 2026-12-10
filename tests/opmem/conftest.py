def pytest_configure(config):
    config.addinivalue_line("markers", "slow: needs a model download; runs only with OPM_SLOW=1")
