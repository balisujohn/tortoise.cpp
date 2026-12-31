use crate::Error;
use crate::client::Call;
use crate::client::SendRequestResult;
use base64::Engine;
use base64::prelude::BASE64_STANDARD;
use http::{Method, Request};

use super::TestSliceExt;
use super::scenario::Scenario;

#[test]
fn write_request() {
    let scenario = Scenario::builder().get("https://q.test").build();

    let mut call = scenario.to_send_request();

    assert!(!call.can_proceed());

    let mut o = vec![0; 1024];

    let n = call.write(&mut o).unwrap();
    assert_eq!(n, 32);

    let cmp = "\
        GET / HTTP/1.1\r\n\
        host: q.test\r\n\
        \r\n";

    assert_eq!(o[..n].as_str(), cmp);
    assert!(call.can_proceed());
}

#[test]
fn short_buffer() {
    let scenario = Scenario::builder().get("https://q.test").build();

    let mut call = scenario.to_send_request();

    assert!(!call.can_proceed());

    // Buffer too short to hold entire request
    let mut output = vec![0; 10];

    let r = call.write(&mut output);

    assert_eq!(r.unwrap_err(), Error::OutputOverflow);
    assert!(!call.can_proceed());
}

#[test]
fn proceed_without_body() {
    let scenario = Scenario::builder().get("https://q.test").build();

    let mut call = scenario.to_send_request();
    call.write(&mut vec![0; 1024]).unwrap();

    match call.proceed() {
        Ok(Some(SendRequestResult::RecvResponse(_))) => {}
        _ => panic!("Mehod without body should result in RecvResponse"),
    }
}

#[test]
fn proceed_with_body() {
    let scenario = Scenario::builder().post("https://q.test").build();

    let mut call = scenario.to_send_request();
    call.write(&mut vec![0; 1024]).unwrap();

    match call.proceed() {
        Ok(Some(SendRequestResult::SendBody(_))) => {}
        _ => panic!("Method with body should result in SendBody"),
    }
}

#[test]
fn proceed_with_await_100() {
    let scenario = Scenario::builder()
        .post("https://q.test")
        .header("expect", "100-continue")
        .build();

    let mut call = scenario.to_send_request();
    call.write(&mut vec![0; 1024]).unwrap();

    match call.proceed() {
        Ok(Some(SendRequestResult::Await100(_))) => {}
        _ => panic!("Method with body and Expect: 100-continue should result in Await100"),
    }
}

#[test]
fn proceed_without_body_and_expect_100() {
    let scenario = Scenario::builder()
        // GET should not result in Await100 since
        // there is no body to send.
        .get("https://q.test")
        .header("expect", "100-continue")
        .build();

    let mut call = scenario.to_send_request();
    call.write(&mut vec![0; 1024]).unwrap();

    match call.proceed() {
        Ok(Some(SendRequestResult::RecvResponse(_))) => {}
        _ => panic!("Method without body and Expect: 100-continue should result in RecvResponse"),
    }
}

#[test]
fn conflicting_body_headers_are_rejected() {
    let req = Request::post("http://example.test/")
        .header("content-length", "5")
        .header("transfer-encoding", "chunked")
        .body(())
        .unwrap();
    let mut call = Call::new(req).unwrap().proceed();
    let mut output = [0; 1024];
    assert_eq!(
        call.write(&mut output).unwrap_err(),
        Error::ConflictingBodyHeaders
    );
}

fn write_absolute_form(request: Request<()>) -> String {
    let mut call = Call::new(request).unwrap();
    call.absolute_form(true);
    let mut call = call.proceed();
    let mut output = vec![0; 1024];
    let n = call.write(&mut output).unwrap();
    output[..n].as_str().to_string()
}

#[test]
fn absolute_form_request_line() {
    for (uri, line) in [
        (
            "http://q.test:8080/path?x=1",
            "GET http://q.test:8080/path?x=1 HTTP/1.1\r\n",
        ),
        ("http://q.test", "GET http://q.test/ HTTP/1.1\r\n"),
        ("http://q.test?x=1", "GET http://q.test/?x=1 HTTP/1.1\r\n"),
        ("http://q.test:80/a", "GET http://q.test/a HTTP/1.1\r\n"),
        ("https://q.test:443/a", "GET https://q.test/a HTTP/1.1\r\n"),
        (
            "http://[::1]:8080/a",
            "GET http://[::1]:8080/a HTTP/1.1\r\n",
        ),
        ("http://[::1]/a", "GET http://[::1]/a HTTP/1.1\r\n"),
    ] {
        let written = write_absolute_form(Request::get(uri).body(()).unwrap());
        assert!(written.starts_with(line), "{uri}: {written:?}");
    }
}

#[test]
fn absolute_form_keeps_host_header() {
    let written = write_absolute_form(Request::get("http://q.test:8080/a").body(()).unwrap());

    let cmp = "\
        GET http://q.test:8080/a HTTP/1.1\r\n\
        host: q.test:8080\r\n\
        \r\n";
    assert_eq!(written, cmp);
}

#[test]
fn absolute_form_leaves_out_userinfo() {
    let written = write_absolute_form(Request::get("http://user:pass@q.test/a").body(()).unwrap());

    assert!(written.starts_with("GET http://q.test/a HTTP/1.1\r\n"));
    assert!(!written.contains("user:pass"));
    // The target credentials still go in Authorization.
    assert!(written.contains("authorization: Basic dXNlcjpwYXNz\r\n"));
}

#[test]
fn userinfo_is_percent_decoded() {
    for (userinfo, credentials) in [
        ("us%40er:p%3Ass%2F%25", &b"us@er:p:ss/%"[..]),
        ("us%40er", b"us@er:"),
        ("a+b:c+d", b"a+b:c+d"),
        ("user:p%2540ss", b"user:p%40ss"),
        ("user:%2f%2F", b"user://"),
        ("user:%xx%4G%41%2", b"user:%xx%4GA%2"),
        ("user:100%", b"user:100%"),
        ("user:%E5%FF", b"user:\xE5\xFF"),
    ] {
        let uri = format!("http://{userinfo}@q.test/a");
        let written = write_absolute_form(Request::get(uri).body(()).unwrap());

        let header = format!(
            "authorization: Basic {}\r\n",
            BASE64_STANDARD.encode(credentials)
        );
        assert!(written.contains(&header), "{userinfo}: {written}");
    }
}

#[test]
fn absolute_form_does_not_apply_to_connect() {
    let request = Request::builder()
        .method(Method::CONNECT)
        .uri("q.test:443")
        .body(())
        .unwrap();
    let written = write_absolute_form(request);

    assert!(written.starts_with("CONNECT q.test:443 HTTP/1.1\r\n"));
}
