from unittest.mock import patch, call
from injector import Injector

def test_inject_sets_clipboard_and_pastes():
    inj = Injector()
    with patch("injector.pyperclip.copy") as mock_copy, \
         patch("injector.pyautogui.hotkey") as mock_hotkey:
        inj.inject("hello world")
        mock_copy.assert_called_once_with("hello world")
        mock_hotkey.assert_called_once_with("command", "v")

def test_inject_empty_string_does_nothing():
    inj = Injector()
    with patch("injector.pyperclip.copy") as mock_copy, \
         patch("injector.pyautogui.hotkey") as mock_hotkey:
        inj.inject("")
        mock_copy.assert_not_called()
        mock_hotkey.assert_not_called()

def test_inject_whitespace_only_does_nothing():
    inj = Injector()
    with patch("injector.pyperclip.copy") as mock_copy, \
         patch("injector.pyautogui.hotkey") as mock_hotkey:
        inj.inject("   ")
        mock_copy.assert_not_called()
        mock_hotkey.assert_not_called()
