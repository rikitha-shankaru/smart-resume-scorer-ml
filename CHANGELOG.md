# Changelog

All notable changes to the Smart Resume Scorer ML project.

## [2.0.0] - 2024-12

### Added
- Simple web UI at `/test` endpoint for easy resume testing
- Enhanced API documentation with step-by-step instructions
- Improved error handling and validation
- Cache-busting headers in web UI to prevent browser caching issues

### Fixed
- **Experience Extraction**: Fixed critical bug where experience years were incorrectly calculated
  - Now correctly identifies EXPERIENCE section (ignores EDUCATION dates)
  - Handles future dates properly (e.g., "Aug 2025 – Present" is now correctly ignored)
  - Fixed month approximation bug - now uses actual months (Aug=8, Feb=2) instead of defaulting to June
  - Correctly merges overlapping date ranges
  - Improved regex patterns for better section detection
  - Fixed future date check to include month comparison, not just year
- Fixed frontend data parsing for detailed analysis tab
- Fixed semantic similarity and skill overlap display in web UI
- Fixed number formatting in frontend (handles NaN values gracefully)

### Improved
- Enhanced EXPERIENCE section detection with multiple fallback patterns
- Better date range parsing and merging logic with actual month extraction
- Improved frontend error handling and number formatting
- More robust feature extraction with validation checks
- Better edge case handling (empty resumes, invalid dates, future-only dates)

### Changed
- Default model type set to `baseline` in config.yaml
- Improved API response structure for explainability endpoint
- Enhanced web UI with better visualizations and error messages

## [1.0.0] - Initial Release

### Features
- Baseline, Transformer, and Ensemble ML models
- Comprehensive feature extraction engine
- FastAPI REST API
- Streamlit dashboard
- MLflow integration
- Docker deployment
- CI/CD pipeline

