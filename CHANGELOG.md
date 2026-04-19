# Changelog

All notable changes to DeepCode will be documented in this file.

## [1.0.8] - 2026-03-30

### Changed
- Increase per-call max_tokens from 8192 to 16384 in both workflow files to accommodate reasoning models (e.g. MiniMax M2.5) that use tokens for `<think>` blocks
- Upgrade openai SDK from 2.15.0 to 2.30.0 in deepcode conda env
- Configure MiniMax M2.5 as LLM provider via OpenAI-compatible endpoint
- Enable comprehensive mode (indexing) by default in CLI — `--optimized` flag disables it

---

## [1.0.7] - 2026-03-28

### Fixed
- **Missing LoopDetector import**: Added `from utils.loop_detector import LoopDetector, ProgressTracker` to both `workflows/code_implementation_workflow.py` and `workflows/code_implementation_workflow_index.py` — was causing `NameError: name 'LoopDetector' is not defined` at code implementation phase

### Changed
- **Config cleanup**: Resolved merge conflict markers in `mcp_agent.config.yaml`, removed duplicate `filesystem` server entry
- **LLM provider config**: Configured for GPT-5-nano via OpenAI API (`mcp_agent.config.yaml` and `mcp_agent.secrets.yaml`)
- **Secrets YAML**: Removed explicit empty `api_key: ""` field that was preventing env var fallback in mcp_agent's pydantic BaseSettings

### Tested
- Full pipeline run with GPT-5-nano on "Bridging Data Gaps in Diffusion Models" paper — completed successfully
- DeepSeek API: auth works but incompatible with mcp_agent's multi-part message content format (400 error)
- MiniMax M2.5 API: connectivity verified but requires separate API key (not interchangeable with Anthropic/OpenAI keys)

---

## [1.0.6-jm] - 2025-10-19

### Added
- **Dynamic Model Limit Detection**: New `utils/model_limits.py` module that automatically detects and adapts to any LLM model's token limits and pricing
- **Loop Detection System**: `utils/loop_detector.py` prevents infinite loops by detecting repeated tool calls, timeouts, and progress stalls
- **Progress Tracking**: 8-phase progress tracking (5% → 100%) with file-level progress indicators in both UI and terminal
- **Abort Mechanism**: "Stop Processing" button in UI with global abort flag for clean process termination
- **Cache Cleanup Scripts**: `start_clean.bat` and `start_clean.ps1` to clear Python cache before starting
- **Enhanced Error Display**: Real-time error messages in both UI and terminal with timestamps
- **File Progress Tracking**: Shows files completed/total with estimated time remaining

### Fixed
- **Critical: False Error Detection**: Fixed overly aggressive error detection that was marking successful operations as failures, causing premature abort and empty file generation
- **Critical: Empty File Generation**: Files now contain actual code instead of being empty (2-byte files)
- **Unique Folder Naming**: Each project run now creates `paper_{timestamp}` folders instead of reusing `pdf_output`
- **PDF Save Location**: PDFs now save to `deepcode_lab/papers/` instead of system temp directory
- **Duplicate Folder Prevention**: Added session state caching to prevent duplicate folder creation on UI reruns
- **Token Limit Compliance**: Fixed `max_tokens` to respect model limits dynamically (e.g., gpt-4o-mini's 16,384 token limit)
- **Empty Plan Detection**: System now fails early with clear error messages when initial plan is empty or invalid
- **Process Hanging**: Fixed infinite loops and hanging on errors - process now exits cleanly
- **Token Cost Tracking**: Restored accurate token usage and cost display (was showing $0.0000)
- **PDF to Markdown Conversion**: Fixed automatic conversion and file location handling
- **Document Segmentation**: Properly uses configured 50K character threshold from `mcp_agent.config.yaml`
- **Error Propagation**: Abort mechanism now properly stops process after 10 consecutive real errors

### Changed
- **Model-Aware Token Management**: Token limits now adapt automatically based on configured model instead of hardcoded values
- **Cost Calculation**: Dynamic pricing based on actual model rates (OpenAI, Anthropic)
- **Retry Logic**: Token limits for retries now respect model maximum (87.5% → 95% → 98% of max)
- **Segmentation Workflow**: Better integration with code implementation phase
- **Error Handling**: Enhanced error propagation - errors no longer reported as "success"
- **UI Display**: Shows project folder name after PDF conversion for better visibility
- **Terminal Logging**: Added timestamps to all progress messages

### Technical Improvements
- Added document-segmentation server to code implementation workflow for better token management
- Improved error handling in agent orchestration engine with proper cleanup
- Enhanced subprocess handling on Windows (hide console windows, prevent hanging)
- Better LibreOffice detection on Windows using direct path checking
- Fixed input data format consistency (JSON with `paper_path` key)
- Added comprehensive logging throughout the pipeline
- Improved resource cleanup on errors and process termination

### Documentation
- Translated Chinese comments to English in core workflow files
- Added inline documentation for new utility modules
- Created startup scripts with clear usage instructions

### Breaking Changes
- None - all changes are backward compatible

### Known Issues
- Terminal may show trailing "Calling Tool..." line after completion (cosmetic display artifact - process completes successfully)
- Some Chinese comments remain in non-critical files (cli, tools) - translation in progress
- tiktoken package optional warning (doesn't affect functionality)

### Success Metrics
- ✅ Complete end-to-end workflow: DOCX upload → PDF conversion → Markdown → Segmentation → Planning → Code generation
- ✅ Files generated with actual code content (15+ files with proper implementation)
- ✅ Single folder per project run (no duplicates)
- ✅ Dynamic token management working across different models
- ✅ Accurate cost tracking per model
- ✅ Clean process termination with proper error handling

---

## [1.0.5] - Previous Release

See previous releases for earlier changes.

