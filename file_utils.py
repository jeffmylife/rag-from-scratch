from typing import List, Tuple
from pathlib import Path
import os


ALLOWED_TEXT_EXTENSIONS = {
    '.txt', '.md', '.markdown', '.rst',
    '.py', '.js', '.ts', '.jsx', '.tsx', '.java', '.cpp', '.c', '.h', '.hpp',
    '.go', '.rs', '.rb', '.php', '.swift', '.kt', '.scala',
    '.json', '.yaml', '.yml', '.toml', '.ini', '.cfg', '.conf', '.env',
    '.csv', '.tsv',
    '.xml', '.html', '.htm',
    '.sql', '.sh', '.bash', '.zsh', '.fish',
    '.log', '.r', '.m', '.vim',
}

BLOCKED_EXTENSIONS = {
    '.pdf', '.doc', '.docx', '.xls', '.xlsx', '.ppt', '.pptx',
    '.png', '.jpg', '.jpeg', '.gif', '.bmp', '.svg', '.ico', '.webp',
    '.zip', '.tar', '.gz', '.bz2', '.7z', '.rar', '.tgz',
    '.exe', '.dll', '.so', '.dylib', '.bin',
    '.mp3', '.mp4', '.avi', '.mov', '.wav', '.flac',
    '.db', '.sqlite', '.sqlite3',
    '.pyc', '.pyo', '.class', '.o', '.obj',
}


def get_file_extension(file_path: str) -> str:
    return Path(file_path).suffix.lower()


def is_text_file(file_path: str) -> bool:
    ext = get_file_extension(file_path)
    return ext in ALLOWED_TEXT_EXTENSIONS


def is_blocked_file(file_path: str) -> bool:
    ext = get_file_extension(file_path)
    return ext in BLOCKED_EXTENSIONS


def validate_file_path(file_path: str) -> Tuple[bool, str]:
    path = Path(file_path)
    
    if not path.exists():
        return False, f"File does not exist: {file_path}"
    
    if not path.is_file():
        return False, f"Path is not a file: {file_path}"
    
    if is_blocked_file(file_path):
        ext = get_file_extension(file_path)
        return False, f"File type not allowed: {ext}. This appears to be a binary file."
    
    if not is_text_file(file_path):
        ext = get_file_extension(file_path)
        return False, f"File type not recognized as text: {ext}. If this is a text file, please use a recognized extension."
    
    return True, "File is valid"


def read_text_file(file_path: str, encoding: str = 'utf-8') -> Tuple[bool, str]:
    try:
        with open(file_path, 'r', encoding=encoding) as f:
            content = f.read()
        return True, content
    except UnicodeDecodeError:
        try:
            with open(file_path, 'r', encoding='latin-1') as f:
                content = f.read()
            return True, content
        except Exception as e:
            return False, f"Error reading file: {str(e)}"
    except Exception as e:
        return False, f"Error reading file: {str(e)}"


def find_text_files(directory: str, pattern: str = "*", recursive: bool = False) -> List[str]:
    path = Path(directory)
    
    if not path.exists() or not path.is_dir():
        return []
    
    if recursive:
        files = path.rglob(pattern)
    else:
        files = path.glob(pattern)
    
    text_files = []
    for file_path in files:
        if file_path.is_file() and is_text_file(str(file_path)):
            text_files.append(str(file_path))
    
    return text_files


def get_file_info(file_path: str) -> dict:
    path = Path(file_path)
    
    if not path.exists():
        return {}
    
    stat = path.stat()
    
    return {
        'name': path.name,
        'extension': get_file_extension(file_path),
        'size': stat.st_size,
        'is_text': is_text_file(file_path),
        'is_blocked': is_blocked_file(file_path),
    }
