from .gui.app import main

if __name__ == "__main__":  # worker processes (forkserver/spawn) re-import __main__
    main()
