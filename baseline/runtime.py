"""Locate a JDK and configure Pyserini before the JVM is started."""

import os
import re
import subprocess
from pathlib import Path


def configure_runtime() -> dict:
    import pyserini

    project = Path(__file__).resolve().parents[1]
    java_home = os.environ.get("JAVA_HOME")
    if not java_home:
        result = subprocess.run(["java", "-XshowSettings:properties", "-version"], capture_output=True, text=True, errors="replace", check=True)
        match = re.search(r"java\.home\s*=\s*(.+)", result.stderr + result.stdout)
        if not match:
            raise RuntimeError("Cannot determine JAVA_HOME; set it to a compatible JDK")
        java_home = match.group(1).strip()
    os.environ["JAVA_HOME"] = java_home
    candidates = [Path(java_home) / "bin/server/jvm.dll", Path(java_home) / "lib/server/libjvm.so"]
    for path in candidates:
        if path.is_file():
            os.environ.setdefault("JVM_PATH", str(path))
            break
    jars = Path(pyserini.__file__).parent / "resources/jars"
    # Pyjnius on Windows loses non-ASCII absolute classpaths. The same jar is
    # addressable through an ASCII relative path when Python runs at project root.
    os.chdir(project)
    os.environ["ANSERINI_CLASSPATH"] = os.path.relpath(jars, project)
    os.environ.setdefault("PYTHONUTF8", "1")
    return {"java_home": java_home, "jvm_path": os.environ.get("JVM_PATH"), "anserini_classpath": os.environ["ANSERINI_CLASSPATH"]}
