"""Reader-facing method names shared by reports, figures and summary tables."""


def method_label(method):
    return "True weights" if method == "Oracle" else method
