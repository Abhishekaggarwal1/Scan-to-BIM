"""Intermediate JSON export and validation for ScanToBimModel."""

import json
from pathlib import Path
from typing import Dict, Any, Union
from scan_to_bim.bim.models import ScanToBimModel


def export_model_to_json(model: ScanToBimModel, output_path: Union[str, Path], indent: int = 2) -> Path:
    """Exports a ScanToBimModel instance to a formatted JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    data = model.to_dict()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent)
    
    return path


def load_model_from_json(json_path: Union[str, Path]) -> Dict[str, Any]:
    """Loads and returns the raw JSON dictionary from file."""
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"BIM JSON file not found: {path}")
    
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
