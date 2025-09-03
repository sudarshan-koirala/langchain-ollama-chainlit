"""
Shared pytest fixtures for the test suite.

This module provides common fixtures that can be used across all tests.
"""

import os
import tempfile
from pathlib import Path
from unittest.mock import Mock, MagicMock
import pytest


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def temp_file(temp_dir):
    """Create a temporary file in the temp directory."""
    temp_file_path = temp_dir / "test_file.txt"
    temp_file_path.write_text("test content")
    return temp_file_path


@pytest.fixture
def mock_config():
    """Provide a mock configuration object."""
    config = {
        "api_key": "test_api_key",
        "model": "test_model",
        "temperature": 0.7,
        "max_tokens": 1000,
        "debug": True,
    }
    return config


@pytest.fixture
def mock_env_vars(monkeypatch):
    """Set up mock environment variables for testing."""
    test_env_vars = {
        "TEST_MODE": "true",
        "API_KEY": "test_key_12345",
        "LOG_LEVEL": "DEBUG",
    }
    
    for key, value in test_env_vars.items():
        monkeypatch.setenv(key, value)
    
    return test_env_vars


@pytest.fixture
def mock_pdf_content():
    """Provide mock PDF content for testing PDF processing."""
    return {
        "text": "This is sample PDF content for testing purposes.",
        "metadata": {
            "title": "Test Document",
            "author": "Test Author",
            "pages": 1,
        }
    }


@pytest.fixture
def mock_vector_store():
    """Provide a mock vector store for testing RAG functionality."""
    mock_store = MagicMock()
    mock_store.add_documents = Mock(return_value=None)
    mock_store.similarity_search = Mock(return_value=[
        {"content": "mock document 1", "score": 0.9},
        {"content": "mock document 2", "score": 0.8},
    ])
    return mock_store


@pytest.fixture
def mock_llm_response():
    """Provide mock LLM responses for testing."""
    return {
        "answer": "This is a mock response from the language model.",
        "source_documents": [
            {"content": "source doc 1", "metadata": {"page": 1}},
            {"content": "source doc 2", "metadata": {"page": 2}},
        ],
        "confidence": 0.85,
    }


@pytest.fixture
def sample_questions():
    """Provide sample questions for testing the RAG system."""
    return [
        "What is the main topic of the document?",
        "Can you summarize the key points?",
        "What are the technical requirements mentioned?",
        "Who are the target users?",
    ]


@pytest.fixture(autouse=True)
def clean_test_files():
    """Automatically clean up any test files after each test."""
    yield
    # Cleanup logic runs after each test
    test_files = [
        "test_output.txt",
        "test_database.db",
        "test_index.pkl",
    ]
    
    for file in test_files:
        if os.path.exists(file):
            os.remove(file)


@pytest.fixture(scope="session")
def test_data_dir():
    """Provide the path to test data directory."""
    return Path(__file__).parent / "data"


# Custom pytest markers for different test categories
pytest.mark.unit = pytest.mark.unit
pytest.mark.integration = pytest.mark.integration  
pytest.mark.slow = pytest.mark.slow