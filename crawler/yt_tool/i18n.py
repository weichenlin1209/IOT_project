"""Small shared translation dictionary used in GUI and worker processes."""

UI_LANG_DICT = {}


def tr(text):
    """多語系翻譯引擎：預設回傳原文，若有字典對應則替換"""
    return UI_LANG_DICT.get(text, text)


def _init_worker(lang_dict):
    """供 multiprocessing 等子處理程序啟動時注入語系字典"""
    UI_LANG_DICT.update(lang_dict)
