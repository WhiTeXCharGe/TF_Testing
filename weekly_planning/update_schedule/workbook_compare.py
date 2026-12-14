from __future__ import annotations

import io
import posixpath
import re
import xml.dom.minidom
import zlib
from pathlib import Path
from typing import TypedDict
from urllib.parse import unquote, urlsplit
from xml.parsers.expat import ExpatError
from zipfile import BadZipFile, ZipFile


class WorkbookCompareError(Exception):
    """Raised when a workbook cannot be compared."""


class WorkbookComparison(TypedDict):
    changed: bool
    added: list[str]
    removed: list[str]
    modified: list[str]


def _read_zip_contents(path: Path) -> dict[str, bytes]:
    """ExcelファイルのZIPを検証し、内部ファイル名と内容を返す。"""
    path = Path(path)
    if path.suffix.lower() not in (".xlsx", ".xlsm"):
        raise WorkbookCompareError(f"未対応のファイル形式です: {path}")

    try:
        with ZipFile(path, "r") as archive:
            entries = archive.infolist()
            names = [entry.filename for entry in entries]
            if len(names) != len(set(names)):
                raise WorkbookCompareError(f"ZIP内部に同名ファイルが重複しています: {path}")
            if "[Content_Types].xml" not in names:
                raise WorkbookCompareError(f"Open XMLの構成情報がありません: {path}")

            contents = {}
            for entry in entries:
                data = archive.read(entry)
                if not entry.is_dir():
                    contents[entry.filename] = data
            _validate_package(contents)
            return contents
    except (BadZipFile, OSError, RuntimeError, ValueError, EOFError, NotImplementedError, zlib.error) as error:
        raise WorkbookCompareError(f"ファイルを読み取れません: {path}: {error}") from error


_CUSTOM_XML_NS = "http://schemas.openxmlformats.org/officeDocument/2006/customXml"
_DCTERMS_NS = "http://purl.org/dc/terms/"
_REVISION_NS = "http://schemas.microsoft.com/office/spreadsheetml/2014/revision"
_XML_NS = "http://www.w3.org/XML/1998/namespace"
_XMLNS_NS = "http://www.w3.org/2000/xmlns/"
_CONTENT_TYPES_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
_RELATIONSHIPS_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_OFFICE_DOCUMENT_RELS = {
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument",
    "http://purl.oclc.org/ooxml/officeDocument/relationships/officeDocument",
}
_WORKBOOK_TYPES = {
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml",
    "application/vnd.ms-excel.sheet.macroEnabled.main+xml",
}
_SPREADSHEET_NAMESPACES = {
    "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "http://purl.oclc.org/ooxml/spreadsheetml/main",
}
_PROJECT_FIELDS = (b"ID", b"CMG", b"DPB", b"GC")
_XML_PATHS = {
    "customXml/itemProps1.xml",
    "docProps/core.xml",
    "xl/workbook.xml",
}


def _parse_xml(data: bytes, internal_path: str):
    """XMLを解析し、不正な内容やDOCTYPEを比較不能として通知する。"""
    try:
        document = xml.dom.minidom.parseString(data)
    except (ExpatError, LookupError) as error:
        raise WorkbookCompareError(f"{internal_path} のXMLを解析できません: {error}") from error

    if document.doctype is not None:
        raise WorkbookCompareError(f"{internal_path} のDOCTYPEは未対応です")
    return document


def _validate_package(contents: dict[str, bytes]) -> None:
    """構成情報からブック本体を特定し、形式宣言とXMLルートを確認する。"""
    content_types_path = "[Content_Types].xml"
    relationships_path = "_rels/.rels"
    if relationships_path not in contents:
        raise WorkbookCompareError(f"{relationships_path} がありません")

    content_types = _parse_xml(contents[content_types_path], content_types_path)
    root = content_types.documentElement
    if (root.namespaceURI, root.localName) != (_CONTENT_TYPES_NS, "Types"):
        raise WorkbookCompareError(f"{content_types_path} の構成情報が不正です")

    relationships = _parse_xml(contents[relationships_path], relationships_path)
    root = relationships.documentElement
    if (root.namespaceURI, root.localName) != (_RELATIONSHIPS_NS, "Relationships"):
        raise WorkbookCompareError(f"{relationships_path} の構成情報が不正です")
    workbook_relations = [
        node for node in root.childNodes
        if node.nodeType == node.ELEMENT_NODE
        and (node.namespaceURI, node.localName) == (_RELATIONSHIPS_NS, "Relationship")
        and node.getAttribute("Type") in _OFFICE_DOCUMENT_RELS
    ]
    if len(workbook_relations) != 1 or workbook_relations[0].getAttribute("TargetMode") not in ("", "Internal"):
        raise WorkbookCompareError(f"{relationships_path} のブック参照が不正です")
    target = urlsplit(workbook_relations[0].getAttribute("Target"))
    if target.scheme or target.netloc or target.query or target.fragment or not target.path:
        raise WorkbookCompareError(f"{relationships_path} のブック参照が不正です")
    workbook_path = posixpath.normpath(unquote(target.path).lstrip("/"))
    if workbook_path == ".." or workbook_path.startswith("../") or workbook_path not in contents:
        raise WorkbookCompareError(f"ブック本体がありません: {workbook_path}")

    overrides = [
        node for node in content_types.documentElement.childNodes
        if node.nodeType == node.ELEMENT_NODE
        and (node.namespaceURI, node.localName) == (_CONTENT_TYPES_NS, "Override")
        and unquote(node.getAttribute("PartName")) == "/" + workbook_path
    ]
    defaults = [
        node for node in content_types.documentElement.childNodes
        if node.nodeType == node.ELEMENT_NODE
        and (node.namespaceURI, node.localName) == (_CONTENT_TYPES_NS, "Default")
        and node.getAttribute("Extension").casefold() == posixpath.splitext(workbook_path)[1][1:].casefold()
    ]
    declarations = overrides if overrides else defaults
    if len(declarations) != 1 or declarations[0].getAttribute("ContentType") not in _WORKBOOK_TYPES:
        raise WorkbookCompareError(f"{content_types_path} のブック形式が不正です")
    workbook = _parse_xml(contents[workbook_path], workbook_path)
    root = workbook.documentElement
    if root.localName != "workbook" or root.namespaceURI not in _SPREADSHEET_NAMESPACES:
        raise WorkbookCompareError(f"{workbook_path} はExcelブックのXMLではありません")


def _xml_comparison_value(data: bytes, internal_path: str):
    """指定XMLのコピー依存値を除外し、表現差を吸収した比較値を返す。"""
    document = _parse_xml(data, internal_path)

    if internal_path == "docProps/core.xml":
        elements = document.getElementsByTagNameNS(_DCTERMS_NS, "modified")
        if len(elements) > 1:
            raise WorkbookCompareError(f"{internal_path} にmodifiedが複数あります")
        for element in elements:
            for child in list(element.childNodes):
                if child.nodeType not in (child.TEXT_NODE, child.CDATA_SECTION_NODE):
                    raise WorkbookCompareError(f"{internal_path} のmodifiedが不正です")
                element.removeChild(child)
                child.unlink()

    if internal_path == "xl/workbook.xml":
        for element in document.getElementsByTagNameNS(_REVISION_NS, "revisionPtr"):
            if element.hasAttribute("documentId"):
                element.setAttribute("documentId", "")

    # Prefixes in values may be QName or markup-compatibility references.
    value_tokens = set()
    for element in document.getElementsByTagName("*"):
        for i in range(element.attributes.length):
            attr = element.attributes.item(i)
            if attr.namespaceURI != _XMLNS_NS:
                value_tokens.update(re.findall(r"[\w.-]+", attr.value))
        for child in element.childNodes:
            if child.nodeType in (child.TEXT_NODE, child.CDATA_SECTION_NODE):
                value_tokens.update(re.findall(r"[\w.-]+", child.data))

    def xml_value(node, preserve_space=False):
        """DOMノードを空白保持の指定を考慮して比較用の値に変換する。"""
        if node.nodeType == node.ELEMENT_NODE:
            space = node.getAttributeNS(_XML_NS, "space")
            if space == "preserve":
                preserve_space = True
            elif space == "default":
                preserve_space = False

            attrs = tuple(sorted(
                (attr.namespaceURI or "", attr.localName or attr.name, attr.value)
                for attr in (node.attributes.item(i) for i in range(node.attributes.length))
                if attr.namespaceURI != _XMLNS_NS
            ))
            namespaces = tuple(sorted(
                (attr.localName if attr.prefix == "xmlns" and attr.localName in value_tokens else "", attr.value)
                for attr in (node.attributes.item(i) for i in range(node.attributes.length))
                if attr.namespaceURI == _XMLNS_NS
            ))
            element_only = (
                internal_path == "customXml/itemProps1.xml"
                and node.namespaceURI == _CUSTOM_XML_NS
                and node.localName in ("datastoreItem", "schemaRefs")
                and not preserve_space
                and not any(
                    child.nodeType in (child.TEXT_NODE, child.CDATA_SECTION_NODE)
                    and child.data.strip()
                    for child in node.childNodes
                )
            )
            child_nodes = [
                child for child in node.childNodes
                if not (
                    element_only
                    and child.nodeType == child.TEXT_NODE
                    and child.data.isspace()
                )
            ]
            children = []
            for child in child_nodes:
                if child.nodeType in (child.TEXT_NODE, child.CDATA_SECTION_NODE):
                    if children and children[-1][0] == child.TEXT_NODE:
                        children[-1] = (child.TEXT_NODE, children[-1][1] + child.data)
                    else:
                        children.append((child.TEXT_NODE, child.data))
                else:
                    children.append(xml_value(child, preserve_space))
            children = tuple(children)
            if (
                element_only
                and node.localName == "schemaRefs"
                and all(
                    child.nodeType == child.ELEMENT_NODE
                    and child.namespaceURI == _CUSTOM_XML_NS
                    and child.localName == "schemaRef"
                    for child in child_nodes
                )
            ):
                children = tuple(sorted(children, key=repr))
            return (node.nodeType, node.namespaceURI or "", node.localName or node.tagName,
                    attrs, namespaces, children)
        if node.nodeType == node.DOCUMENT_NODE:
            return (node.nodeType, tuple(xml_value(child) for child in node.childNodes))
        return (node.nodeType, node.toxml())

    return xml_value(document)


def _project_comparison_value(data: bytes) -> bytes:
    """VBA PROJECTの必須4項目を検証し、その値を比較対象から除外する。"""
    lines = data.splitlines(keepends=True)
    found = set()
    in_properties = True
    result = []
    for line in lines:
        content = line.rstrip(b"\r\n")
        ending = line[len(content):]
        if content.startswith(b"["):
            in_properties = False
        key, separator, value = content.partition(b"=")
        if in_properties and separator and key in _PROJECT_FIELDS:
            if key in found:
                raise WorkbookCompareError("VBA PROJECTに重複した項目があります")
            found.add(key)
            if key == b"ID":
                pattern = rb'"\{[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\}"'
            else:
                pattern = rb'"(?:[0-9a-fA-F]{2})+"'
            if re.fullmatch(pattern, value) is None:
                raise WorkbookCompareError(f"VBA PROJECTの{key.decode('ascii')}が不正です")
            result.append(key + b'=""' + ending)
        else:
            result.append(line)
    if found != set(_PROJECT_FIELDS):
        raise WorkbookCompareError("VBA PROJECTに必要な項目がありません")
    return b"".join(result)


def _vba_comparison_value(data: bytes):
    """OLEの日時を除き、ルート・ストレージ・ストリームを比較用に変換する。"""
    try:
        import olefile
    except ImportError as error:
        raise WorkbookCompareError("VBA比較にはolefileが必要です") from error

    try:
        with olefile.OleFileIO(
            io.BytesIO(data), raise_defects=olefile.DEFECT_INCORRECT
        ) as ole:
            entries = {}
            for path in [[]] + ole.listdir(streams=True, storages=True):
                entry_type = ole.get_type(path)
                value = None
                if entry_type == olefile.STGTY_STREAM:
                    value = ole.openstream(path).read()
                    if path == ["PROJECT"]:
                        value = _project_comparison_value(value)
                entries[tuple(path)] = (entry_type, ole.getclsid(path), value)
            if ("PROJECT",) not in entries or entries[("PROJECT",)][0] != olefile.STGTY_STREAM:
                raise WorkbookCompareError("VBA PROJECTストリームがありません")
            return entries
    except (OSError, ValueError, IndexError, OverflowError) as error:
        raise WorkbookCompareError(f"VBAプロジェクトを読み取れません: {error}") from error


def _comparison_value(name: str, data: bytes):
    """内部ファイルの種類に応じた比較値を返し、通常ファイルはバイト列を使う。"""
    if name in _XML_PATHS:
        return _xml_comparison_value(data, name)
    if name == "xl/vbaProject.bin":
        return _vba_comparison_value(data)
    return data


def compare_workbooks_ignoring_copy_changes(
    reference: Path, work_copy: Path
) -> WorkbookComparison:
    """01・02コピーを比較し、内部ファイルの追加・削除・変更を名前順で返す。

    指定されたコピー依存の差は除外する。比較不能な場合は
    WorkbookCompareErrorを送出する。
    """
    reference_files = _read_zip_contents(reference)
    work_files = _read_zip_contents(work_copy)
    reference_values = {
        name: _comparison_value(name, data) for name, data in reference_files.items()
    }
    work_values = {
        name: _comparison_value(name, data) for name, data in work_files.items()
    }
    reference_names = set(reference_values)
    work_names = set(work_values)
    added = sorted(work_names - reference_names)
    removed = sorted(reference_names - work_names)
    modified = sorted(
        name for name in reference_names & work_names
        if reference_values[name] != work_values[name]
    )
    return {
        "changed": bool(added or removed or modified),
        "added": added,
        "removed": removed,
        "modified": modified,
    }
