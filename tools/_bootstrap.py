"""Permet de lancer les outils depuis la racine du dépôt : python tools\\xxx.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
