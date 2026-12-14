"""
Web article content extractor for podcast generation.

This module provides functionality to extract article content from web URLs using
the newspaper3k library. It handles downloading and parsing web pages to extract
the main article text while filtering out navigation, ads, and other non-content.

Example:
    >>> from podcast_llm.extractors.web import WebSourceDocument
    >>> extractor = WebSourceDocument('https://example.com/article')
    >>> content = extractor.extract()
    >>> print(content)
    'The main article text content...'

The module supports:
- Downloading and parsing web article content
- Intelligent extraction of main article text
- Filtering out non-content elements like navigation and ads
- Error handling for failed downloads or parsing

The extracted article text is returned as plain text and can be used as source
material for podcast episode generation. The module handles errors gracefully if
articles fail to download or parse properly.
"""

import ipaddress
import socket
from typing import Optional
from urllib.parse import urljoin, urlparse

import requests
from podcast_llm.extractors.base import BaseSourceDocument
from newspaper import Article, ArticleException


_MAX_REDIRECTS = 5
_REQUEST_TIMEOUT = 10


def _is_public_ip(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


def _validate_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ('http', 'https'):
        raise ValueError(f'Unsupported URL scheme: {parsed.scheme}')
    if not parsed.hostname:
        raise ValueError(f'URL has no hostname: {url}')

    port = parsed.port or (443 if parsed.scheme == 'https' else 80)
    try:
        addresses = socket.getaddrinfo(
            parsed.hostname,
            port,
            type=socket.SOCK_STREAM
        )
    except socket.gaierror as e:
        raise ValueError(f'Could not resolve hostname {parsed.hostname}: {e}') from e

    if not addresses:
        raise ValueError(f'No addresses found for hostname: {parsed.hostname}')

    for _, _, _, _, sockaddr in addresses:
        if not _is_public_ip(sockaddr[0]):
            raise ValueError(
                f'URL resolves to a non-public address: {parsed.hostname}'
            )


def _fetch_html(url: str) -> str:
    current_url = url
    for _ in range(_MAX_REDIRECTS + 1):
        _validate_url(current_url)
        response = requests.get(
            current_url,
            allow_redirects=False,
            timeout=_REQUEST_TIMEOUT
        )
        if response.is_redirect:
            location = response.headers.get('Location')
            if not location:
                raise ArticleException(f'Redirect without Location for URL: {current_url}')
            current_url = urljoin(current_url, location)
            continue
        response.raise_for_status()
        return response.text
    raise ArticleException(f'Too many redirects for URL: {url}')


class WebSourceDocument(BaseSourceDocument):
    """Extracts text content from web articles using the newspaper3k library.

    This class handles extracting article content from web URLs by downloading and parsing
    the page HTML. It uses newspaper3k to intelligently identify and extract the main
    article text while filtering out navigation, ads, and other non-content elements.

    Example:
        >>> extractor = WebSourceDocument('https://example.com/article')
        >>> content = extractor.extract() 
        >>> print(content)
        'The main article text content...'

    Attributes:
        src (str): The web article URL
        src_type (str): Always 'Website'
        title (str): The extracted article title
        content (Optional[str]): The extracted article text
    """
    def __init__(self, source: str) -> None:
        self.src = source
        self.src_type = 'Website'
        self.title = f"{self.src_type}: {source}"
        self.content: Optional[str] = None

    def extract(self) -> str:
        html = _fetch_html(self.src)
        article = Article(self.src)
        article.set_html(html)
        article.parse()

        if not article.text:
            raise ArticleException(f"No website text found for URL: {self.src}")
        
        self.title = article.title
        self.content = article.text
