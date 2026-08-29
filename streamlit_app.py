import sys
import os

# Adiciona a pasta src/ ao Python path para que 'import urbsense' funcione
# Necessário para o Streamlit Cloud encontrar os módulos do pacote src/urbsense
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

# Importa e executa o app principal do Urbsense
from urbsense.app import *  # noqa: F401, F403
