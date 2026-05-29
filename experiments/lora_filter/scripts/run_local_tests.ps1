$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "experiments/lora_filter/src"
python -m unittest discover -s experiments/lora_filter/tests -v
