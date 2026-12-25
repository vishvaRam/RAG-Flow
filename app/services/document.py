import asyncio
import hashlib
import os
import tempfile
from dataclasses import dataclass
from typing import Any, Literal

from fastapi import UploadFile
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import get_settings
from app.core.database import db_manager
from app.core.logging import logger
from app.services.vector import vector_service

settings = get_settings()


@dataclass
class DocumentIndexResult:
    status: Literal["indexed", "replaced", "unchanged", "skipped"]
    chunks_indexed: int


class DocumentService:
    """PDF text extractor using Marker with chunking and vector storage."""

    def __init__(self):
        self._converter = None
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", " ", ""],
        )

    def _get_converter(self):
        if self._converter is None:
            from marker.config.parser import ConfigParser
            from marker.converters.pdf import PdfConverter
            from marker.models import create_model_dict
            from marker.processors.text import TextProcessor
            from marker.util import classes_to_strings

            config_parser = ConfigParser(
                {
                    "mode": "fast",
                    "disable_ocr": True,
                    "disable_image_extraction": True,
                    "output_format": "markdown",
                }
            )
            # Marker 2.2.1's TextProcessor sets has_continuation on Table blocks,
            # which do not define that field and raise ValueError on table-heavy PDFs.
            processors = [
                processor
                for processor in PdfConverter.default_processors
                if processor is not TextProcessor
            ]
            self._converter = PdfConverter(
                config=config_parser.generate_config_dict(),
                artifact_dict=create_model_dict(),
                processor_list=classes_to_strings(processors),
                renderer=config_parser.get_renderer(),
            )
        return self._converter

    def _sync_parse(self, file_path: str) -> list[str]:
        from marker.output import text_from_rendered

        converter = self._get_converter()
        rendered = converter(file_path)
        markdown, _, _ = text_from_rendered(rendered)
        return self.splitter.split_text(markdown or "")

    async def _check_existing(self, file_hash: str, filename: str) -> tuple[bool, bool]:
        """Returns (same_hash_exists, filename_exists) in this collection."""
        query = """
            SELECT
                bool_or(e.cmetadata->>'file_hash' = $2) AS same_hash_exists,
                bool_or(e.cmetadata->>'source' = $3) AS filename_exists
            FROM langchain_pg_embedding e
            JOIN langchain_pg_collection c ON c.uuid = e.collection_id
            WHERE c.name = $1
              AND (e.cmetadata->>'file_hash' = $2 OR e.cmetadata->>'source' = $3);
        """
        async with db_manager.acquire_pg() as conn:
            row = await conn.fetchrow(
                query, settings.COLLECTION_NAME, file_hash, filename
            )
        return bool(row["same_hash_exists"]), bool(row["filename_exists"])

    async def process_and_index_pdf(
        self, file: UploadFile, metadata: dict[str, Any], overwrite: bool = False
    ) -> DocumentIndexResult:
        filename = file.filename or ""
        content = await file.read()
        file_hash = hashlib.sha256(content).hexdigest()

        same_hash_exists, filename_exists = await self._check_existing(
            file_hash, filename
        )
        if same_hash_exists:
            logger.info(
                f"Skipping already indexed PDF (hash {file_hash[:12]}...): {filename}"
            )
            return DocumentIndexResult(status="unchanged", chunks_indexed=0)
        if filename_exists and not overwrite:
            logger.info(
                f"Skipping duplicate filename '{filename}' with different content; "
                "pass overwrite=true to replace it."
            )
            return DocumentIndexResult(status="skipped", chunks_indexed=0)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        try:
            if filename_exists and overwrite:
                logger.info(f"Overwriting '{filename}', deleting old chunks.")
                await self.delete_document(filename)

            logger.info(f"Parsing PDF via Marker thread pool: {filename}")
            chunks = await asyncio.to_thread(self._sync_parse, tmp_path)
            documents = [
                Document(
                    page_content=chunk,
                    metadata={
                        **metadata,
                        "source": filename,
                        "file_hash": file_hash,
                        "chunk_index": i,
                    },
                )
                for i, chunk in enumerate(chunks)
            ]
            await vector_service.add_documents(documents)
            return DocumentIndexResult(
                status="replaced" if filename_exists else "indexed",
                chunks_indexed=len(documents),
            )
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    async def delete_document(self, filename: str) -> int:
        """Deletes all indexed chunks of the document from vector store."""
        return await vector_service.delete_by_filename(filename)


document_service = DocumentService()
