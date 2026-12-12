"""Open/Closed model registry supporting decorator-based architecture registration."""

from typing import Callable, Dict, List, Optional, Type


class ModelRegistry:
    """Central factory/registry enabling new segmentation architectures without modifying engine code."""

    _registry: Dict[str, Type] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[Type], Type]:
        """Decorator that registers a segmentation model class under `name`."""
        def decorator(model_cls: Type) -> Type:
            cls._registry[name] = model_cls
            return model_cls

        return decorator

    @classmethod
    def create(
        cls,
        name: str,
        num_classes: int,
        hf_token: Optional[str] = None,
    ):
        """Instantiate a registered model by name."""
        if name not in cls._registry:
            available = ", ".join(sorted(cls._registry.keys()))
            raise ValueError(f"Unknown model '{name}'. Registered models: [{available}]")
        model_cls = cls._registry[name]
        if getattr(model_cls, "requires_hf_token", False):
            return model_cls(num_classes=num_classes, hf_token=hf_token)
        return model_cls(num_classes=num_classes)

    @classmethod
    def list_models(cls) -> List[str]:
        """Return sorted list of registered model names."""
        return sorted(cls._registry.keys())
