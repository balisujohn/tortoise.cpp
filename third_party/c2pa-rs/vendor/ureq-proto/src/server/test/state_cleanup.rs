use http::{Request, Response, Version};

use crate::CloseReason;
use crate::server::state::Cleanup;
use crate::server::{RecvRequestResult, Reply, SendResponseResult};

use super::scenario::Scenario;

#[test]
fn http10_with_keep_alive() {
    // Create a scenario with an HTTP/1.0 request with "connection: keep-alive" header
    let scenario = Scenario::builder()
        .request(
            Request::get("/path")
                .version(Version::HTTP_10)
                .header("connection", "keep-alive")
                .body(())
                .unwrap(),
        )
        .response(
            Response::builder()
                .status(200)
                .header("content-length", "0")
                .body(())
                .unwrap(),
        )
        .build();

    // Get a Reply in the Cleanup state
    let reply = scenario.to_cleanup();

    // Verify that we don't need to close the connection
    assert!(!reply.must_close_connection());
}

#[test]
fn reuse_connection() {
    // Create a scenario with a GET request and a response
    let scenario = Scenario::builder()
        .get("/path")
        .response(
            Response::builder()
                .status(200)
                .header("content-length", "0")
                .body(())
                .unwrap(),
        )
        .build();

    // Get a Reply in the Cleanup state
    let reply = scenario.to_cleanup();

    // Verify that we don't need to close the connection
    assert!(!reply.must_close_connection());
}

#[test]
fn close_due_to_client_connection_close() {
    // Create a scenario with a GET request with "connection: close" header
    let scenario = Scenario::builder()
        .request(
            Request::get("/path")
                .header("connection", "close")
                .body(())
                .unwrap(),
        )
        .response(
            Response::builder()
                .status(200)
                .header("content-length", "0")
                .body(())
                .unwrap(),
        )
        .build();

    // Get a Reply in the Cleanup state
    let reply = scenario.to_cleanup();

    // Verify that we must close the connection
    assert!(reply.must_close_connection());

    // Verify the close reason
    let inner = reply.inner();
    assert_eq!(
        *inner.close_reason.first().unwrap(),
        CloseReason::ClientConnectionClose
    );
}

#[test]
fn close_due_to_server_connection_close() {
    // Create a scenario with a GET request and a response with "connection: close" header
    let scenario = Scenario::builder()
        .get("/path")
        .response(
            Response::builder()
                .status(200)
                .header("connection", "close")
                .header("content-length", "0")
                .body(())
                .unwrap(),
        )
        .build();

    // Get a Reply in the Cleanup state
    let reply = scenario.to_cleanup();

    // Verify that we must close the connection
    assert!(reply.must_close_connection());

    // Verify the close reason
    let inner = reply.inner();
    assert_eq!(
        *inner.close_reason.first().unwrap(),
        CloseReason::ServerConnectionClose
    );
}

#[test]
fn close_due_to_server_connection_close_token() {
    for value in ["Close", "upgrade, Close"] {
        let scenario = Scenario::builder()
            .get("/path")
            .response(
                Response::builder()
                    .header("connection", value)
                    .header("content-length", "0")
                    .body(())
                    .unwrap(),
            )
            .build();
        let reply = scenario.to_cleanup();
        assert!(
            reply
                .inner()
                .close_reason
                .contains(&CloseReason::ServerConnectionClose)
        );
    }
}

#[test]
fn close_due_to_http10() {
    // Create a scenario with an HTTP/1.0 request
    let scenario = Scenario::builder()
        .request(
            Request::get("/path")
                .version(Version::HTTP_10)
                .body(())
                .unwrap(),
        )
        .response(
            Response::builder()
                .status(200)
                .header("content-length", "0")
                .body(())
                .unwrap(),
        )
        .build();

    // Get a Reply in the Cleanup state
    let reply = scenario.to_cleanup();

    // Verify that we must close the connection
    assert!(reply.must_close_connection());

    // Verify the close reason
    let inner = reply.inner();
    assert_eq!(
        *inner.close_reason.first().unwrap(),
        CloseReason::CloseDelimitedBody
    );
}

// Connection options are comma-separated tokens compared case-insensitively.
// https://www.rfc-editor.org/rfc/rfc9110#section-7.6.1

#[test]
fn close_due_to_client_connection_close_capitalized() {
    let scenario = Scenario::builder()
        .request(
            Request::get("/path")
                .header("connection", "Close")
                .body(())
                .unwrap(),
        )
        .response(
            Response::builder()
                .status(200)
                .header("content-length", "0")
                .body(())
                .unwrap(),
        )
        .build();

    let reply = scenario.to_cleanup();

    assert!(reply.must_close_connection());

    let inner = reply.inner();
    assert!(
        inner
            .close_reason
            .contains(&CloseReason::ClientConnectionClose)
    );
}

#[test]
fn close_due_to_client_connection_close_in_list() {
    let scenario = Scenario::builder()
        .request(
            Request::get("/path")
                .header("connection", "keep-alive, close")
                .body(())
                .unwrap(),
        )
        .response(
            Response::builder()
                .status(200)
                .header("content-length", "0")
                .body(())
                .unwrap(),
        )
        .build();

    let reply = scenario.to_cleanup();

    assert!(reply.must_close_connection());

    let inner = reply.inner();
    assert!(
        inner
            .close_reason
            .contains(&CloseReason::ClientConnectionClose)
    );
}

#[test]
fn http10_with_keep_alive_capitalized() {
    // "Connection: Keep-Alive" is the common spelling in the wild.
    let scenario = Scenario::builder()
        .request(
            Request::get("/path")
                .version(Version::HTTP_10)
                .header("connection", "Keep-Alive")
                .body(())
                .unwrap(),
        )
        .response(
            Response::builder()
                .status(200)
                .header("content-length", "0")
                .body(())
                .unwrap(),
        )
        .build();

    let reply = scenario.to_cleanup();

    assert!(!reply.must_close_connection());
}

#[test]
fn reuse_connection_after_forced_head_body() {
    let input = b"HEAD /path HTTP/1.1\r\nhost: example.com\r\ncontent-length: 5\r\n\r\nhello";

    let mut reply = Reply::new().unwrap();
    reply.force_recv_body();
    let (input_used, _) = reply.try_request(input).unwrap();

    let Some(RecvRequestResult::RecvBody(mut reply)) = reply.proceed() else {
        panic!("Expected RecvBody state");
    };
    let mut output = [0; 16];
    assert_eq!(
        reply.read(&input[input_used..], &mut output).unwrap(),
        (5, 5)
    );

    // The body was read, so there is no reason to close.
    let reply = reply.proceed().unwrap();
    assert!(reply.inner().close_reason.is_empty());
}

#[test]
fn close_due_to_body_ignored_by_method() {
    const BODY: &str = "GET /b HTTP/1.1\r\nhost: evil\r\n\r\n";
    assert_eq!(BODY.len(), 31);

    for target in ["HEAD /a", "CONNECT a:443"] {
        for header in [
            "content-length: 31",
            "content-length: 031, 31",
            "transfer-encoding: chunked",
        ] {
            let input = format!("{target} HTTP/1.1\r\nhost: a\r\n{header}\r\n\r\n{BODY}");
            let reply = cleanup_after(&input);

            // The body is still on the connection and must not be read as a request.
            assert!(reply.must_close_connection(), "{target} {header}");
            assert_eq!(
                reply.inner().close_reason.first(),
                Some(&CloseReason::UnreadRequestBody)
            );
        }
    }
}

#[test]
fn reuse_connection_after_method_without_body() {
    for target in ["HEAD /a", "CONNECT a:443"] {
        for header in ["", "content-length: 0\r\n", "content-length: 00, 0\r\n"] {
            let input = format!("{target} HTTP/1.1\r\nhost: a\r\n{header}\r\n");
            let reply = cleanup_after(&input);

            assert!(!reply.must_close_connection(), "{target} {header}");
        }
    }
}

/// Answers one request without touching its body.
fn cleanup_after(input: &str) -> Reply<Cleanup> {
    let mut reply = Reply::new().unwrap();
    let (_, request) = reply.try_request(input.as_bytes()).unwrap();
    assert!(request.is_some());

    let Some(RecvRequestResult::ProvideResponse(reply)) = reply.proceed() else {
        panic!("Expected ProvideResponse state");
    };

    // Not a 2xx, because that turns a CONNECT into a tunnel.
    let response = Response::builder()
        .status(404)
        .header("content-length", "0")
        .body(())
        .unwrap();
    let mut reply = reply.provide(response).unwrap();
    reply.write(&mut [0; 1024]).unwrap();

    let SendResponseResult::Cleanup(reply) = reply.proceed() else {
        panic!("Expected Cleanup state");
    };
    reply
}
