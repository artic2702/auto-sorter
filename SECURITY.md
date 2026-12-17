# Security Policy

## Privacy & Security Posture

Auto-Sorter is designed as a 100% offline Windows desktop application:

- No outbound network requests, analytics, or telemetry.
- All face detection, face recognition, clustering, and exports run locally using bundled ONNX models.
- Library data stays inside your chosen `.autosorter/` directory and local application preferences (`QSettings`).
- Data inside `.autosorter/` (`library.db`, `thumbs/`, `face_thumbs/`, `collections.json`, `autosorter.log`) is stored **unencrypted on disk** (protected by your operating system account and file permissions, not encryption at rest).

## Reporting a Vulnerability or Privacy Issue

If you discover a security, crash, or image-parsing issue (for example in malformed image/EXIF handling or export path sanitization):

- **Do not attach private photos, SQLite databases (`library.db`), or personal folder paths.**
- Reproduce the issue using a minimal synthetic file or redacted stack trace when possible.
- Report the issue through GitHub Security Advisories (preferred for sensitive issues) or GitHub Issues at <https://github.com/artic2702/auto-sorter>.
