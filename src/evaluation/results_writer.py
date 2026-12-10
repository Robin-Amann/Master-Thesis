from pathlib import Path
from datetime import datetime
import json

class ResultsWriter :
    def __init__(self, file_path: str | Path, clear_existing_file: bool = False):
        if type(file_path) == str :
            file_path = Path(file_path)

        self.file_path = file_path
        self._init_file(clear_existing_file)

    def _init_file(self, clear_existing_file: bool = False) -> None :
        assert self.file_path.name.endswith(".json")
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
            
        with self.file_path.open("w+", encoding="utf-8") as file:
            if file.read() == "" or clear_existing_file :
                file.write("[]")


    def write(self, results: dict | list[dict]) -> None:
        """Append results to the current file."""
        if type(results) == dict :
            results = [results]

        with self.file_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        data = data + results 

        with self.file_path.open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=4)


    def change_file(self, next_filename: str) -> None:
        """Close the current file (and start a new one)."""
        self.file_path = self.file_path.parent / next_filename
        self._init_file()


    def __enter__(self):
        return self


    def __exit__(self, exc_type, exc_value, traceback):
        self.close()