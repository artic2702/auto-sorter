"""Where the app keeps its small preferences (theme, speed mode, window position)."""

from PySide6.QtCore import QSettings


def app_settings() -> QSettings:
    """
    Open the app's settings: the Windows registry normally, a temporary file in tests.

    QSettings("AutoSorter", "Auto-Sorter") looks equivalent but always uses the registry, ignoring
    QSettings.setDefaultFormat(), so tests could not be kept away from the user's real settings.
    """
    return QSettings(
        QSettings.defaultFormat(), QSettings.Scope.UserScope, "AutoSorter", "Auto-Sorter"
    )
