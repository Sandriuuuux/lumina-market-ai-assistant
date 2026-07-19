import os
import subprocess
import sys
from pathlib import Path


DATABASE_DIRECTORY = Path("chroma_db")
DATABASE_FILE = DATABASE_DIRECTORY / "chroma.sqlite3"

TRUE_VALUES = {"1", "true", "yes", "on"}


def should_rebuild_index() -> bool:
    """
    Determina si la base vectorial debe reconstruirse.

    Se reconstruye cuando:
    - No existe la base Chroma.
    - REBUILD_INDEX está activado.
    """

    rebuild_value = os.getenv(
        "REBUILD_INDEX",
        "false",
    ).strip().lower()

    rebuild_requested = rebuild_value in TRUE_VALUES
    database_missing = not DATABASE_FILE.exists()

    return rebuild_requested or database_missing


def build_vector_database() -> None:
    """
    Ejecuta ingest.py usando el mismo intérprete de Python.
    """

    print("=" * 60)
    print("Preparando la base vectorial de Lúmina Market...")
    print("=" * 60)

    subprocess.run(
        [sys.executable, "ingest.py"],
        check=True,
    )


def start_streamlit() -> None:
    """
    Inicia Streamlit en una dirección accesible desde Docker.
    """

    port = os.getenv("PORT", "8501")

    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app.py",
        "--server.address=0.0.0.0",
        f"--server.port={port}",
        "--server.headless=true",
        "--browser.gatherUsageStats=false",
    ]

    print("=" * 60)
    print(f"Iniciando Lumi en el puerto {port}...")
    print("=" * 60)

    os.execv(
        sys.executable,
        command,
    )


def main() -> None:
    if should_rebuild_index():
        build_vector_database()
    else:
        print(
            "La base vectorial ya existe. "
            "No es necesario reconstruirla."
        )

    start_streamlit()


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        print()
        print("No fue posible construir la base vectorial.")
        print(f"Código de salida: {error.returncode}")
        raise SystemExit(error.returncode)
    except Exception as error:
        print()
        print("No fue posible iniciar la aplicación.")
        print(f"Detalle: {error}")
        raise SystemExit(1)