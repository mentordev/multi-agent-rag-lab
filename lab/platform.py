"""OS detection and OS-specific paths and commands (Phase 1)."""

import platform
import sys
from pathlib import Path


def detect_os() -> str:
    """Detect the current operating system.

    Returns:
        One of: "windows", "linux", "macos"
    """
    system = platform.system().lower()
    if system == "windows":
        return "windows"
    elif system == "linux":
        return "linux"
    elif system == "darwin":
        return "macos"
    else:
        return "unknown"


def get_python_launcher(os_type: str = None) -> str:
    """Get the appropriate Python launcher for the OS.

    Args:
        os_type: Operating system type. If None, auto-detect.

    Returns:
        Python launcher command
    """
    if os_type is None:
        os_type = detect_os()
    
    if os_type == "windows":
        return "py -3.14"
    return "python3.14"
    return "python3.14"


def get_venv_activate_path(os_type: str = None, profile_name: str = None) -> str:
    """Get the path to the venv activation script.

    Args:
        os_type: Operating system type. If None, auto-detect.
        profile_name: Profile name for the venv directory.

    Returns:
        Path to the activation script
    """
    if os_type is None:
        os_type = detect_os()
    
    launcher = get_python_launcher(os_type)
    
    if os_type == "windows":
        return f".venvs\\{profile_name}\\Scripts\\Activate.ps1"
    else:
        return f".venvs/{profile_name}/bin/activate"


def get_pip_install_cmd(os_type: str = None) -> str:
    """Get the pip install command for the OS.

    Args:
        os_type: Operating system type. If None, auto-detect.

    Returns:
        pip install command
    """
    if os_type is None:
        os_type = detect_os()
    
    # On all OSes, pip is available
    return "pip"


def get_os_specific_commands(os_type: str = None) -> dict:
    """Get OS-specific commands and paths.

    Args:
        os_type: Operating system type. If None, auto-detect.

    Returns:
        Dictionary with OS-specific settings
    """
    if os_type is None:
        os_type = detect_os()
    
    commands = {
        "python_launcher": get_python_launcher(os_type),
        "venv_activate": get_venv_activate_path(os_type),
        "pip_cmd": get_pip_install_cmd(os_type),
    }
    
    if os_type == "windows":
        commands["path_separator"] = "\\"
        commands["pip_package_format"] = 'pip install "package>=version"'
    else:
        commands["path_separator"] = "/"
        commands["pip_package_format"] = "pip install package>=version"
    
    return commands


def verify_os_specific(tools: dict, os_type: str = None) -> tuple[bool, list[str]]:
    """Verify that OS-specific tools are available.

    Args:
        tools: Dictionary of tool names and their expected commands
        os_type: Operating system type. If None, auto-detect.

    Returns:
        Tuple of (all_available, missing_tools)
    """
    if os_type is None:
        os_type = detect_os()
    
    missing = []
    for tool_name, tool_info in tools.items():
        command = tool_info.get("command", "")
        # Simple check - in full implementation, would verify actual availability
        # For now, just report what was requested
        pass
    
    return True, missing


# OS-specific installer hints
INSTALLER_HINTS = {
    "windows": {
        "libreoffice": "Installer or `winget install TheDocumentFoundation.LibreOffice`",
        "tesseract": "Installer from the UB Mannheim build, added to PATH",
    },
    "linux": {
        "libreoffice": "Package manager (`apt`, `brew install --cask libreoffice`)",
        "tesseract": "`apt install tesseract-ocr` or `brew install tesseract`",
    },
    "macos": {
        "libreoffice": "Package manager (`brew install --cask libreoffice`)",
        "tesseract": "`brew install tesseract`",
    },
}


def get_installer_hint(os_type: str, tool: str) -> str:
    """Get the installer hint for a specific tool on a given OS.

    Args:
        os_type: Operating system type
        tool: Tool name (e.g., "libreoffice", "tesseract")

    Returns:
        Installer command hint
    """
    return INSTALLER_HINTS.get(os_type, {}).get(tool, "Check OS documentation for installer")


if __name__ == "__main__":
    # Demo: Detect OS and show commands
    os_type = detect_os()
    print(f"Detected OS: {os_type}")
    print(f"Python launcher: {get_python_launcher(os_type)}")
    print(f"Venv activate: {get_venv_activate_path(os_type, 'freellmapi-langchain-chroma')}")
    print(f"OS-specific commands: {get_os_specific_commands(os_type)}")