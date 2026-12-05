import os


def resolve_storage_path(storage_root, relative_path):
    root = os.path.realpath(storage_root)
    candidate = os.path.realpath(os.path.join(root, relative_path))
    try:
        common_path = os.path.commonpath([root, candidate])
    except ValueError as error:
        raise ValueError("Invalid storage path") from error
    if os.path.normcase(common_path) != os.path.normcase(root):
        raise ValueError("Invalid storage path")
    return candidate


def remove_storage_file(storage_root, relative_path):
    path = resolve_storage_path(storage_root, relative_path)
    if os.path.isfile(path):
        os.remove(path)
    return path
