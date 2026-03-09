import pyperclip
import pyautogui

class Injector:
    def inject(self, text: str):
        """Copy text to clipboard and paste at current cursor position."""
        if not text.strip():
            return
        pyperclip.copy(text)
        pyautogui.hotkey("command", "v")
