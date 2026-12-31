use http::{Method, Response, StatusCode, header};

use crate::client::test::TestSliceExt;
use crate::client::{RecvResponseResult, RedirectAuthHeaders, SendRequestResult};

use super::scenario::Scenario;

#[test]
fn without_recv_body() {
    let scenario = Scenario::builder()
        .get("https://a.test")
        .redirect(StatusCode::FOUND, "https://b.test")
        .build();

    scenario.to_redirect();
}

#[test]
fn with_recv_body() {
    let scenario = Scenario::builder()
        .get("https://a.test")
        .redirect(StatusCode::FOUND, "https://b.test")
        .recv_body(b"hi there", false)
        .build();

    scenario.to_redirect();
}

#[test]
#[should_panic]
fn with_recv_body_0() {
    let scenario = Scenario::builder()
        .get("https://a.test")
        .redirect(StatusCode::FOUND, "https://b.test")
        .recv_body(b"", false)
        .build();

    scenario.to_recv_body();
}

#[test]
fn absolute_url() {
    let scenario = Scenario::builder()
        .get("https://a.test")
        .redirect(StatusCode::FOUND, "https://b.test")
        .build();

    let call = scenario
        .to_redirect()
        .as_new_call(RedirectAuthHeaders::Never)
        .unwrap()
        .unwrap();

    assert_eq!(&call.uri().to_string(), "https://b.test/");
}

#[test]
fn relative_url_absolute_path() {
    let scenario = Scenario::builder()
        .get("https://a.test")
        .redirect(StatusCode::FOUND, "/foo.html")
        .build();

    let call = scenario
        .to_redirect()
        .as_new_call(RedirectAuthHeaders::Never)
        .unwrap()
        .unwrap();

    assert_eq!(&call.uri().to_string(), "https://a.test/foo.html");
}

#[test]
fn relative_url_relative_path() {
    let scenario = Scenario::builder()
        .get("https://a.test/x/foo.html")
        .redirect(StatusCode::FOUND, "y/bar.html")
        .build();

    let call = scenario
        .to_redirect()
        .as_new_call(RedirectAuthHeaders::Never)
        .unwrap()
        .unwrap();

    assert_eq!(&call.uri().to_string(), "https://a.test/x/y/bar.html");
}

#[test]
fn relative_url_parent_relative() {
    let scenario = Scenario::builder()
        .get("https://a.test/x/foo.html")
        .redirect(StatusCode::FOUND, "../bar.html")
        .build();

    let call = scenario
        .to_redirect()
        .as_new_call(RedirectAuthHeaders::Never)
        .unwrap()
        .unwrap();

    assert_eq!(&call.uri().to_string(), "https://a.test/bar.html");
}

#[test]
fn relative_url_dot_relative() {
    let scenario = Scenario::builder()
        .get("https://a.test/x/foo.html")
        .redirect(StatusCode::FOUND, "./bar.html")
        .build();

    let call = scenario
        .to_redirect()
        .as_new_call(RedirectAuthHeaders::Never)
        .unwrap()
        .unwrap();

    assert_eq!(&call.uri().to_string(), "https://a.test/x/bar.html");
}

#[test]
fn relative_url_dot_dotdot_relative() {
    let scenario = Scenario::builder()
        .get("https://a.test/x/foo.html")
        .redirect(StatusCode::FOUND, "./../bar.html")
        .build();

    let call = scenario
        .to_redirect()
        .as_new_call(RedirectAuthHeaders::Never)
        .unwrap()
        .unwrap();

    assert_eq!(&call.uri().to_string(), "https://a.test/bar.html");
}

#[test]
fn relative_url_parent_overflow_relative() {
    let scenario = Scenario::builder()
        .get("https://a.test/x/foo.html")
        .redirect(StatusCode::FOUND, "../../bar.html")
        .build();

    let call = scenario
        .to_redirect()
        .as_new_call(RedirectAuthHeaders::Never)
        .unwrap()
        .unwrap();

    assert_eq!(call.uri(), "https://a.test/bar.html");
}

#[test]
fn relative_url_query_fragment_and_dot_segments() {
    for (origin, location, expected) in [
        (
            "https://a.test/search?page=1",
            "?page=2",
            "https://a.test/search?page=2",
        ),
        (
            "https://a.test/app/start",
            "login?next=/../../ok#top",
            "https://a.test/app/login?next=/../../ok",
        ),
        ("https://a.test/x/foo.html", "..", "https://a.test/"),
        (
            "https://a.test/x",
            "/My café.pdf",
            "https://a.test/My%20caf%C3%A9.pdf",
        ),
        ("https://a.test?query=1", "next", "https://a.test/next"),
    ] {
        let call = Scenario::builder()
            .get(origin)
            .redirect(StatusCode::FOUND, location)
            .build()
            .to_redirect()
            .as_new_call(RedirectAuthHeaders::Never)
            .unwrap()
            .unwrap();
        assert_eq!(call.uri().to_string(), expected, "{origin} -> {location}");
    }
}

#[test]
fn empty_location_stops_redirect() {
    let call = Scenario::builder()
        .get("https://a.test/start")
        .redirect(StatusCode::FOUND, "")
        .build()
        .to_redirect()
        .as_new_call(RedirectAuthHeaders::Never)
        .unwrap();
    assert!(call.is_none());
}

#[test]
fn last_location_header() {
    let scenario = Scenario::builder()
        .get("https://a.test")
        .response(
            Response::builder()
                .status(StatusCode::MOVED_PERMANENTLY)
                .header("location", "https://b.test")
                .header("location", "https://c.test")
                .header("location", "https://d.test")
                .header("location", "https://e.test")
                .body(())
                .unwrap(),
        )
        .build();

    let call = scenario
        .to_redirect()
        .as_new_call(RedirectAuthHeaders::Never)
        .unwrap()
        .unwrap();

    assert_eq!(&call.uri().to_string(), "https://e.test/");
}

#[test]
fn redirect_methods_and_body_headers() {
    use Outcome::{Get, Keep, Stop};

    enum Outcome {
        Keep,
        Get,
        Stop,
    }

    // Like curl -L, a form POST becomes a GET without its body headers on
    // 301/302/303. We also clear explicit body headers on a method change.
    // Our client cannot replay uploads on 307/308. QUERY follows RFC 10008.
    let statuses = [301, 302, 303, 307, 308];
    let cases = [
        (Method::GET, [Keep, Keep, Keep, Keep, Keep]),
        (Method::HEAD, [Keep, Keep, Keep, Keep, Keep]),
        (Method::POST, [Get, Get, Get, Stop, Stop]),
        (Method::PUT, [Get, Get, Get, Stop, Stop]),
        (Method::PATCH, [Get, Get, Get, Stop, Stop]),
        (Method::DELETE, [Get, Get, Get, Stop, Stop]),
        (Method::OPTIONS, [Get, Get, Get, Keep, Keep]),
        (Method::CONNECT, [Get, Get, Get, Keep, Keep]),
        (Method::TRACE, [Get, Get, Get, Keep, Keep]),
        (Method::QUERY, [Stop, Stop, Get, Stop, Stop]),
    ];

    let form = "application/x-www-form-urlencoded";
    for (method, outcomes) in cases {
        for (code, outcome) in statuses.into_iter().zip(outcomes) {
            let status = StatusCode::from_u16(code).unwrap();
            let mut request = Scenario::builder()
                .method(method.clone(), "https://a.test")
                .header("content-type", form)
                .header("accept", "text/plain");
            let upload = matches!(
                method,
                Method::POST | Method::PUT | Method::PATCH | Method::QUERY
            );
            if upload {
                request = request
                    .header("expect", "100-continue")
                    .send_body("a=b", true);
            }
            let next = request
                .redirect(status, "https://b.test")
                .build()
                .to_redirect()
                .as_new_call(RedirectAuthHeaders::Never)
                .unwrap();

            let context = format!("{method} {code}");
            let (expected_method, content_type) = match outcome {
                Keep => (&method, Some(form)),
                Get => (&Method::GET, None),
                Stop => {
                    assert!(next.is_none(), "{context}");
                    continue;
                }
            };
            let call = next.unwrap_or_else(|| panic!("{context} did not redirect"));
            assert_eq!(call.method(), expected_method, "{context}");
            let headers = call.proceed().headers_map().unwrap();
            let actual = headers
                .get(header::CONTENT_TYPE)
                .map(|v| v.to_str().unwrap());
            assert_eq!(actual, content_type, "{context}");
            assert_eq!(headers[header::ACCEPT], "text/plain", "{context}");
            for name in [
                header::CONTENT_LENGTH,
                header::TRANSFER_ENCODING,
                header::EXPECT,
            ] {
                assert!(!headers.contains_key(&name), "{context} retained {name}");
            }
        }
    }
}

#[test]
fn keep_auth_header_never() {
    let scenario = Scenario::builder()
        .get("https://a.test/foo")
        .header("authorization", "some secret")
        .redirect(StatusCode::FOUND, "https://a.test/bar")
        .build();

    let mut call = scenario
        .to_redirect()
        .as_new_call(RedirectAuthHeaders::Never)
        .unwrap()
        .unwrap()
        .proceed();

    let mut o = vec![0; 1024];

    let n = call.write(&mut o).unwrap();

    let cmp = "\
            GET /bar HTTP/1.1\r\n\
            host: a.test\r\n\
            \r\n";
    assert_eq!(o[..n].as_str(), cmp);
}

#[test]
fn keep_auth_header_same_host() {
    let scenario = Scenario::builder()
        .get("https://a.test:123/foo")
        .header("authorization", "some secret")
        .redirect(StatusCode::FOUND, "https://a.test:234/bar")
        .build();

    let mut call = scenario
        .to_redirect()
        .as_new_call(RedirectAuthHeaders::SameHost)
        .unwrap()
        .unwrap()
        .proceed();

    let mut o = vec![0; 1024];

    let n = call.write(&mut o).unwrap();

    let cmp = "\
            GET /bar HTTP/1.1\r\n\
            host: a.test:234\r\n\
            authorization: some secret\r\n\
            \r\n";
    assert_eq!(o[..n].as_str(), cmp);
}

#[test]
fn dont_keep_auth_header_different_host() {
    let scenario = Scenario::builder()
        .get("https://a.test/foo")
        .header("authorization", "some secret")
        .redirect(StatusCode::FOUND, "https://b.test/bar")
        .build();

    let mut call = scenario
        .to_redirect()
        .as_new_call(RedirectAuthHeaders::SameHost)
        .unwrap()
        .unwrap()
        .proceed();

    let mut o = vec![0; 1024];

    let n = call.write(&mut o).unwrap();

    let cmp = "\
            GET /bar HTTP/1.1\r\n\
            host: b.test\r\n\
            \r\n";
    assert_eq!(o[..n].as_str(), cmp);
}

#[test]
fn dont_keep_cookie_header() {
    let scenario = Scenario::builder()
        .get("https://a.test/foo")
        .header("x-my", "ya")
        .header("cookie", "secret=value")
        .redirect(StatusCode::FOUND, "https://b.test/bar")
        .build();

    let mut call = scenario
        .to_redirect()
        .as_new_call(RedirectAuthHeaders::SameHost)
        .unwrap()
        .unwrap()
        .proceed();

    let mut o = vec![0; 1024];

    let n = call.write(&mut o).unwrap();

    let cmp = "\
            GET /bar HTTP/1.1\r\n\
            host: b.test\r\n\
            x-my: ya\r\n\
            \r\n";
    assert_eq!(o[..n].as_str(), cmp);
}

#[test]
fn keep_host_header_only_for_same_host() {
    for (location, expected) in [
        ("/bar", "virtual.test"),
        ("https://A.test:8443/bar", "virtual.test"),
        ("https://b.test/bar", "b.test"),
        ("//b.test:8443/bar", "b.test:8443"),
    ] {
        let scenario = Scenario::builder()
            .get("https://a.test/foo")
            .header("host", "virtual.test")
            .redirect(StatusCode::FOUND, location)
            .build();

        let mut call = scenario
            .to_redirect()
            .as_new_call(RedirectAuthHeaders::Never)
            .unwrap()
            .unwrap()
            .proceed();

        let mut o = vec![0; 1024];

        let n = call.write(&mut o).unwrap();

        let cmp = format!("GET /bar HTTP/1.1\r\nhost: {expected}\r\n\r\n");
        assert_eq!(o[..n].as_str(), cmp, "{location}");
    }
}

#[test]
fn returning_to_original_host_does_not_restore_host_override() {
    let mut redirect = Scenario::builder()
        .get("https://a.test/")
        .header("host", "virtual.test")
        .redirect(StatusCode::FOUND, "https://b.test/")
        .build()
        .to_redirect();

    let mut output = [0; 1024];
    let mut request = redirect
        .as_new_call(RedirectAuthHeaders::Never)
        .unwrap()
        .unwrap()
        .proceed();
    let n = request.write(&mut output).unwrap();
    assert_eq!(
        output[..n].as_str(),
        "GET / HTTP/1.1\r\nhost: b.test\r\n\r\n"
    );

    let Some(SendRequestResult::RecvResponse(mut response)) = request.proceed().unwrap() else {
        panic!("expected response");
    };
    let input = b"HTTP/1.1 302 Found\r\nLocation: https://a.test/\r\nContent-Length: 0\r\n\r\n";
    response.try_response(input, true).unwrap();
    let Some(RecvResponseResult::Redirect(mut redirect)) = response.proceed() else {
        panic!("expected redirect");
    };

    let mut request = redirect
        .as_new_call(RedirectAuthHeaders::Never)
        .unwrap()
        .unwrap()
        .proceed();
    let n = request.write(&mut output).unwrap();
    assert_eq!(
        output[..n].as_str(),
        "GET / HTTP/1.1\r\nhost: a.test\r\n\r\n"
    );
}

#[test]
fn dont_keep_content_length() {
    let scenario = Scenario::builder()
        .post("https://a.test/foo")
        .header("x-my", "ya")
        .send_body("123", false)
        .redirect(StatusCode::FOUND, "https://b.test/bar")
        .build();

    let mut call = scenario
        .to_redirect()
        .as_new_call(RedirectAuthHeaders::SameHost)
        .unwrap()
        .unwrap()
        .proceed();

    let mut o = vec![0; 1024];

    let n = call.write(&mut o).unwrap();

    let cmp = "\
            GET /bar HTTP/1.1\r\n\
            host: b.test\r\n\
            x-my: ya\r\n\
            \r\n";
    assert_eq!(o[..n].as_str(), cmp);
}

#[test]
fn dont_keep_body_headers_when_method_changes() {
    let scenario = Scenario::builder()
        .post("https://a.test/foo")
        .header("content-encoding", "gzip")
        .header("content-language", "en")
        .header("content-location", "/foo")
        .header("content-type", "application/json")
        .header("expect", "100-continue")
        .header("transfer-encoding", "chunked")
        .header("x-my", "ya")
        .redirect(StatusCode::FOUND, "https://b.test/bar")
        .build();

    let mut call = scenario
        .to_redirect()
        .as_new_call(RedirectAuthHeaders::Never)
        .unwrap()
        .unwrap()
        .proceed();

    let mut o = vec![0; 1024];

    let n = call.write(&mut o).unwrap();

    let cmp = "\
            GET /bar HTTP/1.1\r\n\
            host: b.test\r\n\
            x-my: ya\r\n\
            \r\n";
    assert_eq!(o[..n].as_str(), cmp);
}

#[test]
fn dont_keep_upload_digests_or_last_modified_on_see_other() {
    let digest = "sha-256=:ungWv48Bz+pBQUDeXa4iI7ADYaOWF3qctBD/YfIAFa0=:";
    let scenario = Scenario::builder()
        .put("https://a.test/file")
        .header(
            "digest",
            "SHA-256=ungWv48Bz+pBQUDeXa4iI7ADYaOWF3qctBD/YfIAFa0=",
        )
        .header("content-digest", digest)
        .header("repr-digest", digest)
        .header("last-modified", "Wed, 21 Oct 2015 07:28:00 GMT")
        .send_body("abc", false)
        .redirect(StatusCode::SEE_OTHER, "/receipt")
        .build();

    let mut call = scenario
        .to_redirect()
        .as_new_call(RedirectAuthHeaders::Never)
        .unwrap()
        .unwrap()
        .proceed();

    let mut o = [0; 1024];
    let n = call.write(&mut o).unwrap();
    assert_eq!(
        o[..n].as_str(),
        "GET /receipt HTTP/1.1\r\nhost: a.test\r\n\r\n"
    );
}

#[test]
fn dont_keep_partial_upload_range_or_trailer_on_see_other() {
    let scenario = Scenario::builder()
        .put("https://a.test/file")
        .header("content-range", "bytes 0-2/9")
        .header("trailer", "Content-Digest")
        .send_body("abc", true)
        .redirect(StatusCode::SEE_OTHER, "/receipt")
        .build();

    let mut call = scenario
        .to_redirect()
        .as_new_call(RedirectAuthHeaders::Never)
        .unwrap()
        .unwrap()
        .proceed();

    let mut o = [0; 1024];
    let n = call.write(&mut o).unwrap();
    assert_eq!(
        o[..n].as_str(),
        "GET /receipt HTTP/1.1\r\nhost: a.test\r\n\r\n"
    );
}

#[test]
fn keep_content_type_when_method_is_retained() {
    let scenario = Scenario::builder()
        .get("https://a.test/foo")
        .header("content-type", "application/json")
        .redirect(StatusCode::FOUND, "https://b.test/bar")
        .build();

    let mut call = scenario
        .to_redirect()
        .as_new_call(RedirectAuthHeaders::Never)
        .unwrap()
        .unwrap()
        .proceed();

    let mut o = vec![0; 1024];

    let n = call.write(&mut o).unwrap();

    let cmp = "\
            GET /bar HTTP/1.1\r\n\
            host: b.test\r\n\
            content-type: application/json\r\n\
            \r\n";
    assert_eq!(o[..n].as_str(), cmp);
}

#[test]
fn can_set_cookie_on_redirected_request() {
    let scenario = Scenario::builder()
        .get("https://a.test")
        .header("cookie", "not redirected")
        .redirect(StatusCode::FOUND, "https://b.test")
        .build();

    let mut call = scenario
        .to_redirect()
        .as_new_call(RedirectAuthHeaders::Never)
        .unwrap()
        .unwrap();

    call.header(header::COOKIE, "hello").unwrap();

    let mut call = call.proceed();

    let mut o = vec![0; 1024];

    let n = call.write(&mut o).unwrap();

    let cmp = "\
            GET / HTTP/1.1\r\n\
            cookie: hello\r\n\
            host: b.test\r\n\
            \r\n";
    assert_eq!(o[..n].as_str(), cmp);
}
