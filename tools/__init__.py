"""远程服务调用接口包。

包含两个独立的“调用接口”，每个接口一个文件：

* :class:`tools.ocr.OCRService` —— 远程 OCR（``http://192.168.0.215:11433``）
* :class:`tools.vlm.VLMService` —— 远程 VLM（``http://192.168.0.215:11434``）

本地只做功能逻辑：图片按比例缩小、请求组装、结果解析与落盘；OCR 与识图全部
由远程服务完成，且不在远程服务上保存任何数据（每次调用自带完整上下文）。
VLM 输出按项目要求清洗为「一段不超过 300 token 的中文描述」。

``tools.imaging`` 只是两者共用的图片预处理工具，不属于对外调用接口。
"""

from .imaging import EncodedImage, ImagePrepError, prepare_image
from .ocr import OCRError, OCRLine, OCRResult, OCRService
from .vlm import MAX_OUTPUT_TOKENS, VLMError, VLMResult, VLMService

__all__ = [
    "EncodedImage",
    "ImagePrepError",
    "prepare_image",
    "OCRError",
    "OCRLine",
    "OCRResult",
    "OCRService",
    "MAX_OUTPUT_TOKENS",
    "VLMError",
    "VLMResult",
    "VLMService",
]
