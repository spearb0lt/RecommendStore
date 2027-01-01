"""Sized photo addresses: the same examples as `apps/web/src/lib/photo.test.mjs`."""

from __future__ import annotations

import pytest

from reco.data.photos import named_width, sized_photo

I = "https://m.media-amazon.com/images/I"  # noqa: E741


@pytest.mark.parametrize(
    ("stored", "width", "sized"),
    [
        (f"{I}/41z17ln0ZeL._AC_.jpg", 320, f"{I}/41z17ln0ZeL._AC_SL320_.jpg"),
        (f"{I}/41z17ln0ZeL.jpg", 320, f"{I}/41z17ln0ZeL._SL320_.jpg"),
        (f"{I}/61koCt5nZ-L._AC_SL1500_.jpg", 800, f"{I}/61koCt5nZ-L._AC_SL800_.jpg"),
        (f"{I}/61koCt5nZ-L._SL1500_.jpg", 800, f"{I}/61koCt5nZ-L._SL800_.jpg"),
        (f"{I}/61koCt5nZ-L._AC_UL1500_.jpg", 800, f"{I}/61koCt5nZ-L._AC_SL800_.jpg"),
        (f"{I}/51tduqyx+oL._AC_.jpg", 160, f"{I}/51tduqyx+oL._AC_SL160_.jpg"),
    ],
)
def test_every_address_shape_of_the_catalog_gets_a_sized_address(stored, width, sized):
    assert sized_photo(stored, width) == sized


@pytest.mark.parametrize(
    "url",
    [
        None,
        "",
        "data:image/svg+xml;base64,AAAA",
        "https://example.com/images/I/abc._AC_.jpg",
        "http://m.media-amazon.com/images/I/abc._AC_.jpg",
        f"{I}/abc._AC_.jpg?x=1",
        f"{I}/abc._AC_.gif",
        f"{I}/a/b._AC_.jpg",
        f"{I}/abc._AC_.jpg\n",
    ],
)
def test_addresses_the_rule_does_not_cover_are_left_alone(url):
    assert sized_photo(url, 320) is None
    assert named_width(url) is None


@pytest.mark.parametrize("width", [0, -5, 1.5, True, None])
def test_a_width_that_is_not_a_positive_whole_number_gives_nothing(width):
    assert sized_photo(f"{I}/41z17ln0ZeL._AC_.jpg", width) is None


def test_the_size_an_address_names_is_read():
    assert named_width(f"{I}/61koCt5nZ-L._AC_SL1500_.jpg") == 1500
    assert named_width(f"{I}/61koCt5nZ-L._SL1000_.jpg") == 1000
    assert named_width(f"{I}/41z17ln0ZeL._AC_.jpg") is None
    assert named_width(f"{I}/41z17ln0ZeL.jpg") is None
