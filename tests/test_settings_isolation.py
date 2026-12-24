"""Running the tests must never change the user's real app settings."""
from PySide6.QtCore import QSettings

from autosorter.app.app_settings import app_settings
from autosorter.app.theme import get_theme_manager


def test_settings_are_redirected_away_from_the_registry():
    for settings in (app_settings(), get_theme_manager()._settings()):
        assert settings.format() == QSettings.Format.IniFormat
        assert "qsettings" in settings.fileName()
