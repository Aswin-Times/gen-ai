"""Request the Generalist Gaming Agent kit through Codex's Kaggle MCP client."""

import json
import os
import shutil
import subprocess
import sys
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener
from zipfile import BadZipFile

if __package__:
    from .import_kit import import_kit
else:
    from import_kit import import_kit


PROJECT = Path(__file__).resolve().parents[1]
COMPETITION = "generalist-gaming-agent"
TOOL = "download_competition_data_files"
# Supply the endpoint explicitly even when the CLI ignores project-local config.
SERVER = (f'url="https://www.kaggle.com/mcp",enabled_tools=["{TOOL}"],'
          'bearer_token_env_var="KAGGLE_API_TOKEN"')


def client_options():
    if not os.environ.get("KAGGLE_API_TOKEN", "").strip():
        raise RuntimeError("Set KAGGLE_API_TOKEN to a personal API token from https://www.kaggle.com/settings.")
    return ["-c", "mcp_servers.kaggle={" + SERVER + "}"]


def call_tool(client):
    # Use Codex's local JSON-RPC interface. No model turn or chat history is needed.
    def send(message):
        print(json.dumps(message), file=client.stdin, flush=True)

    def request(number, method, params):
        send({"id": number, "method": method, "params": params})
        for line in client.stdout:
            reply = json.loads(line)
            if "method" in reply:
                if "id" in reply:
                    raise RuntimeError("Codex requested additional interaction. Check Kaggle sign-in.")
                continue
            if reply.get("id") == number:
                if "error" in reply:
                    raise RuntimeError(f"Codex {method} failed. Check network access and Kaggle sign-in.")
                return reply["result"]
        raise RuntimeError("The Codex app server stopped before replying.")

    request(1, "initialize", {"clientInfo": {"name": "gga_kit", "version": "1.0"}})
    send({"method": "initialized"})
    thread = request(2, "thread/start", {"ephemeral": True})["thread"]
    return request(3, "mcpServer/tool/call", {
        "threadId": thread["id"], "server": "kaggle", "tool": TOOL,
        "arguments": {"request": {"competitionName": COMPETITION}},
    })


def trusted_url(url):
    parsed = urlsplit(url)
    hosts = ("kaggle.com", "kaggleusercontent.com", "storage.googleapis.com")
    host = parsed.hostname or ""
    if (parsed.scheme != "https" or parsed.username is not None or parsed.port not in (None, 443)
            or not any(host == domain or host.endswith("." + domain) for domain in hosts)):
        raise RuntimeError("Refusing an unexpected download address.")
    return url


def download_url(result):
    if result.get("isError"):
        raise RuntimeError("Kaggle declined the request. Check sign-in and competition rules acceptance.")
    values = [result.get("structuredContent")]
    values.extend(c.get("text") for c in result.get("content", []) if c.get("type") == "text")
    for value in values:
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                value = value.strip()
        if isinstance(value, dict):
            value = value.get("result", value)
        if isinstance(value, dict):
            value = value.get("url") or value.get("redirectUrl") or value.get("redirect_url")
        if isinstance(value, str) and value.startswith("https://"):
            return trusted_url(value)
    raise RuntimeError("Kaggle returned no download URL. Check competition access.")


class DownloadRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, trusted_url(newurl))


def open_download(url):
    # The temporary URL already grants access. Never forward MCP credentials.
    return build_opener(DownloadRedirect()).open(trusted_url(url), timeout=120)


def check_destination(project):
    data = project / "data"
    if data.is_symlink():
        raise RuntimeError("Refusing a symlinked data folder.")
    archive = data / f"{COMPETITION}.zip"
    for path in (archive, data / "official", project / "logs/kit.json"):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Preserving existing {path}")
    return archive


def download_kit(url, project):
    archive = check_destination(project)
    archive.parent.mkdir(mode=0o700, exist_ok=True)
    with TemporaryDirectory(dir=archive.parent) as tmp:
        stage = Path(tmp) / archive.name
        with open_download(url) as response, stage.open("xb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        # Preserve the full archive without replacing any existing file.
        os.link(stage, archive)
        try:
            return import_kit(archive, project)
        except BaseException:
            if archive.samefile(stage):
                archive.unlink()
            raise


def main():
    os.umask(0o077)
    check_destination(PROJECT)
    options = client_options()
    print(f"Requesting {COMPETITION} with mcp_kaggle_{TOOL} ...", flush=True)
    with subprocess.Popen(["codex", "app-server", *options], cwd=PROJECT, text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as client:
        try:
            url = download_url(call_tool(client))
        finally:
            client.terminate()
    print("Downloading and validating the competition archive ...", flush=True)
    summary = download_kit(url, PROJECT)
    print(f"Imported {summary['files']} files to {PROJECT / 'data/official'}. See logs/kit.json.")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, FileExistsError, BadZipFile) as error:
        sys.exit(str(error))
    except subprocess.CalledProcessError:
        sys.exit("Codex could not authenticate with Kaggle. Check network access or use KAGGLE_API_TOKEN.")
    except (OSError, HTTPException, KeyError, ValueError):
        # Network exceptions can contain the private URL.
        sys.exit("Download failed. Check Codex, network access, disk space and the archive format.")
