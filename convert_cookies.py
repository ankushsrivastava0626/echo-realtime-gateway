import json
import os
from pathlib import Path

source = Path("/root/cookies.txt")
target = Path("/root/cookies.netscape.txt")
cookies = json.loads(source.read_text())
lines = ["# Netscape HTTP Cookie File", "# Converted locally for yt-dlp", ""]
for cookie in cookies:
    domain = str(cookie.get("domain", ""))
    if not domain or not cookie.get("name"):
        continue
    include_subdomains = "TRUE" if domain.startswith(".") else "FALSE"
    if cookie.get("httpOnly"):
        domain = "#HttpOnly_" + domain
    secure = "TRUE" if cookie.get("secure") else "FALSE"
    expires = int(cookie.get("expirationDate") or 0)
    lines.append(
        "\t".join(
            (
                domain,
                include_subdomains,
                str(cookie.get("path") or "/"),
                secure,
                str(expires),
                str(cookie["name"]),
                str(cookie.get("value") or ""),
            )
        )
    )
target.write_text("\n".join(lines) + "\n")
os.chmod(target, 0o600)
