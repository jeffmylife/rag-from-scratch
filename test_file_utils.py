import pytest
import tempfile
import os
from pathlib import Path
from file_utils import (
    get_file_extension,
    is_text_file,
    is_blocked_file,
    validate_file_path,
    read_text_file,
    find_text_files,
    get_file_info,
)


class TestGetFileExtension:
    def test_get_file_extension_lowercase(self):
        assert get_file_extension("file.txt") == ".txt"
        assert get_file_extension("document.py") == ".py"
    
    def test_get_file_extension_uppercase(self):
        assert get_file_extension("FILE.TXT") == ".txt"
        assert get_file_extension("DOCUMENT.PY") == ".py"
    
    def test_get_file_extension_path(self):
        assert get_file_extension("/path/to/file.txt") == ".txt"
        assert get_file_extension("../relative/path.md") == ".md"
    
    def test_get_file_extension_no_extension(self):
        assert get_file_extension("filename") == ""


class TestIsTextFile:
    def test_is_text_file_allowed(self):
        assert is_text_file("file.txt") is True
        assert is_text_file("doc.md") is True
        assert is_text_file("script.py") is True
        assert is_text_file("data.json") is True
        assert is_text_file("config.yaml") is True
    
    def test_is_text_file_blocked(self):
        assert is_text_file("image.png") is False
        assert is_text_file("archive.zip") is False
        assert is_text_file("binary.exe") is False
    
    def test_is_text_file_unknown(self):
        assert is_text_file("file.xyz") is False


class TestIsBlockedFile:
    def test_is_blocked_file_binary(self):
        assert is_blocked_file("image.png") is True
        assert is_blocked_file("doc.pdf") is True
        assert is_blocked_file("archive.zip") is True
    
    def test_is_blocked_file_text(self):
        assert is_blocked_file("file.txt") is False
        assert is_blocked_file("script.py") is False


class TestValidateFilePath:
    def test_validate_file_path_nonexistent(self):
        is_valid, message = validate_file_path("/nonexistent/file.txt")
        assert is_valid is False
        assert "does not exist" in message
    
    def test_validate_file_path_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            is_valid, message = validate_file_path(tmpdir)
            assert is_valid is False
            assert "not a file" in message
    
    def test_validate_file_path_blocked(self):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp.write(b"fake image data")
            tmp.flush()
            
            is_valid, message = validate_file_path(tmp.name)
            
            assert is_valid is False
            assert "not allowed" in message
            
            os.unlink(tmp.name)
    
    def test_validate_file_path_valid(self):
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
            tmp.write(b"test content")
            tmp.flush()
            
            is_valid, message = validate_file_path(tmp.name)
            
            assert is_valid is True
            assert message == "File is valid"
            
            os.unlink(tmp.name)


class TestReadTextFile:
    def test_read_text_file_success(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix=".txt", delete=False, encoding='utf-8') as tmp:
            tmp.write("Test content")
            tmp.flush()
            
            success, content = read_text_file(tmp.name)
            
            assert success is True
            assert content == "Test content"
            
            os.unlink(tmp.name)
    
    def test_read_text_file_nonexistent(self):
        success, content = read_text_file("/nonexistent/file.txt")
        
        assert success is False
        assert "Error reading file" in content
    
    def test_read_text_file_multiline(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix=".txt", delete=False, encoding='utf-8') as tmp:
            tmp.write("Line 1\nLine 2\nLine 3")
            tmp.flush()
            
            success, content = read_text_file(tmp.name)
            
            assert success is True
            assert "Line 1" in content
            assert "Line 2" in content
            
            os.unlink(tmp.name)


class TestFindTextFiles:
    def test_find_text_files_empty_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            files = find_text_files(tmpdir)
            assert files == []
    
    def test_find_text_files_with_text_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            Path(tmpdir, "file1.txt").write_text("content1")
            Path(tmpdir, "file2.md").write_text("content2")
            Path(tmpdir, "image.png").write_bytes(b"fake")
            
            files = find_text_files(tmpdir)
            
            assert len(files) == 2
            assert any("file1.txt" in f for f in files)
            assert any("file2.md" in f for f in files)
    
    def test_find_text_files_with_pattern(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            Path(tmpdir, "file1.txt").write_text("content1")
            Path(tmpdir, "file2.md").write_text("content2")
            
            files = find_text_files(tmpdir, pattern="*.txt")
            
            assert len(files) == 1
            assert "file1.txt" in files[0]
    
    def test_find_text_files_recursive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            subdir = Path(tmpdir, "subdir")
            subdir.mkdir()
            
            Path(tmpdir, "root.txt").write_text("root")
            Path(subdir, "nested.txt").write_text("nested")
            
            files = find_text_files(tmpdir, recursive=True)
            
            assert len(files) == 2
    
    def test_find_text_files_nonexistent_dir(self):
        files = find_text_files("/nonexistent/directory")
        assert files == []


class TestGetFileInfo:
    def test_get_file_info_text_file(self):
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
            tmp.write(b"test content")
            tmp.flush()
            
            info = get_file_info(tmp.name)
            
            assert info['name'] == Path(tmp.name).name
            assert info['extension'] == '.txt'
            assert info['is_text'] is True
            assert info['is_blocked'] is False
            assert info['size'] > 0
            
            os.unlink(tmp.name)
    
    def test_get_file_info_blocked_file(self):
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp.write(b"fake image")
            tmp.flush()
            
            info = get_file_info(tmp.name)
            
            assert info['extension'] == '.png'
            assert info['is_text'] is False
            assert info['is_blocked'] is True
            
            os.unlink(tmp.name)
    
    def test_get_file_info_nonexistent(self):
        info = get_file_info("/nonexistent/file.txt")
        assert info == {}
