import sys
import os

# Adiciona a pasta src/ ao Python path para que 'import urbsense' funcione
# Isso é necessário porque o Streamlit Cloud não instala pacotes com src-layout automaticamente
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

# Importa e executa o app principal
from urbsense.app import *  # noqa: F401, F403