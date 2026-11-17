"""画像层与意图推断（独立派生表，写入现有检索 SQLite）。

源事件库只读；本包只读写 ``profile_*`` 表，不修改 ``units`` / 会话 / 引用 /
反馈等检索表，也不写原始事件库。
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
