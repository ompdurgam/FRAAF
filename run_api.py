import os
import sys


def main():
    project_root = os.path.dirname(__file__)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    import api_server
    api_server.main()


if __name__ == "__main__":
    main()