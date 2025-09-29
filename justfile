# Use Bash for all commands
set shell := ["bash", "-cu"]


# Recipe to initialize a new Git repository, check if you have writing permission in the path to make venv to work
new-project:
    git init
    curl -o .gitignore https://raw.githubusercontent.com/github/gitignore/main/Python.gitignore
    pip install uv
    uv venv .venv
    conda deactivate
    source .venv/bin/activate
    pip install uv
    sudo snap install astral-uv --classic
    uv init
    uv lock
    uv pip freeze > requirements.txt
    

install PACKAGE:
    source .venv/bin/activate
    uv add {{PACKAGE}}
    uv lock
    uv pip freeze > requirements.txt


project-packages:
    source .venv/bin/activate
    uv add pandas
    uv add ipykernel
    uv lock
    uv pip freeze > requirements.txt