"""
Infrastructure validation tests.

These tests verify that the testing infrastructure is properly configured
and all fixtures are working correctly.
"""

import pytest
from pathlib import Path


class TestInfrastructure:
    """Test suite to validate the testing infrastructure setup."""
    
    @pytest.mark.unit
    def test_temp_dir_fixture(self, temp_dir):
        """Test that temp_dir fixture creates a valid temporary directory."""
        assert temp_dir.exists()
        assert temp_dir.is_dir()
        assert temp_dir.name.startswith("tmp")
    
    @pytest.mark.unit
    def test_temp_file_fixture(self, temp_file):
        """Test that temp_file fixture creates a valid temporary file."""
        assert temp_file.exists()
        assert temp_file.is_file()
        assert temp_file.read_text() == "test content"
    
    @pytest.mark.unit
    def test_mock_config_fixture(self, mock_config):
        """Test that mock_config fixture provides expected configuration."""
        assert isinstance(mock_config, dict)
        assert "api_key" in mock_config
        assert "model" in mock_config
        assert mock_config["debug"] is True
    
    @pytest.mark.unit
    def test_mock_env_vars_fixture(self, mock_env_vars):
        """Test that mock_env_vars fixture sets environment variables."""
        import os
        assert os.environ.get("TEST_MODE") == "true"
        assert os.environ.get("API_KEY") == "test_key_12345"
        assert "TEST_MODE" in mock_env_vars
    
    @pytest.mark.unit
    def test_mock_pdf_content_fixture(self, mock_pdf_content):
        """Test that mock_pdf_content fixture provides valid PDF data."""
        assert "text" in mock_pdf_content
        assert "metadata" in mock_pdf_content
        assert isinstance(mock_pdf_content["metadata"], dict)
        assert mock_pdf_content["metadata"]["pages"] == 1
    
    @pytest.mark.unit
    def test_mock_vector_store_fixture(self, mock_vector_store):
        """Test that mock_vector_store fixture provides mock vector store."""
        assert hasattr(mock_vector_store, "add_documents")
        assert hasattr(mock_vector_store, "similarity_search")
        
        # Test mock methods
        mock_vector_store.add_documents([])
        results = mock_vector_store.similarity_search("test query")
        assert len(results) == 2
    
    @pytest.mark.unit
    def test_mock_llm_response_fixture(self, mock_llm_response):
        """Test that mock_llm_response fixture provides valid LLM response."""
        assert "answer" in mock_llm_response
        assert "source_documents" in mock_llm_response
        assert "confidence" in mock_llm_response
        assert len(mock_llm_response["source_documents"]) == 2
    
    @pytest.mark.unit
    def test_sample_questions_fixture(self, sample_questions):
        """Test that sample_questions fixture provides test questions."""
        assert isinstance(sample_questions, list)
        assert len(sample_questions) > 0
        assert all(isinstance(q, str) for q in sample_questions)
    
    @pytest.mark.unit
    def test_pytest_markers_available(self):
        """Test that custom pytest markers are properly configured."""
        # This test will pass if the markers are properly configured
        # If markers are not configured, pytest will show warnings
        assert hasattr(pytest.mark, "unit")
        assert hasattr(pytest.mark, "integration")
        assert hasattr(pytest.mark, "slow")


class TestCoverageIntegration:
    """Test coverage reporting integration."""
    
    @pytest.mark.integration
    def test_coverage_config_exists(self):
        """Test that coverage configuration exists in pyproject.toml."""
        pyproject_path = Path("pyproject.toml")
        assert pyproject_path.exists(), "pyproject.toml should exist"
        
        content = pyproject_path.read_text()
        assert "[tool.coverage.run]" in content
        assert "[tool.coverage.report]" in content
        assert "fail_under = 80" in content


def test_basic_import():
    """Basic test to ensure Python imports work correctly."""
    import sys
    import os
    assert sys.version_info >= (3, 8)
    assert os.path.exists("pyproject.toml")