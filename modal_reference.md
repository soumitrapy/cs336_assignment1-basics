# Modal Usage guide
- Train model
    ```bash
    uv run modal run scripts/modal_train.py
    ```
- Access Modal Volume in shell from terminal
    - From command line: (volume will be mounted in `/mnt/cs336/`)
    
        ```bash
        uv run modal shell --volume cs336
        ```

    - Using `scripts/modal_shell.py` file: (mounted in /cs336/)
        ```bash
        uv run modal shell scripts/modal_shell.py::shell
        ```

- modal secret setting
    - create secret: 
        ```bash
        uv run modal secret create wandb-secret WANDB_API_KEY=your_actual_api_key
        ```

    - view secrets: 
        ```bash
        uv run modal secret list
        ```

