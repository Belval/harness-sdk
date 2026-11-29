//! Expired credentials: a model call that fails because the provider's credentials cannot be
//! loaded (an SSO or Midway session ran out, so `credential_process` exits 1) waits and retries
//! instead of failing the turn. On 11-29 a Midway cookie expired overnight: model calls fell
//! from ~800 an hour to 4, and agents went `errored` one by one, each needing a manual resume
//! once a human had renewed the session. Now each call polls every [`CREDENTIALS_POLL`] until
//! the credentials load again, and the user is told once per outage what to run (agents cannot
//! act on it: their own calls are held too).

use strands_agents::hooks::AfterModelCallEvent;

use super::*;

/// How often a call held on unloadable credentials tries again.
pub const CREDENTIALS_POLL: Duration = Duration::from_secs(60);

/// Who the outage notice is from.
pub const CREDENTIALS_SENDER: &str = "credentials";

/// Whether `error` says the provider's credentials could not be loaded or have expired, which a
/// human renewing the session fixes, as opposed to credentials that were never configured.
pub fn is_credentials_failure(error: &Error) -> bool {
    const MARKS: &[&str] = &[
        "while loading credentials",
        "error retrieving credentials",
        "expiredtoken",
        "security token included in the request is expired",
    ];
    let text = crate::retry::chain(error).to_lowercase();
    MARKS.iter().any(|mark| text.contains(mark))
}

impl Swarm {
    /// Hold `id`'s model calls that fail on unloadable credentials ([`is_credentials_failure`]):
    /// wait [`CREDENTIALS_POLL`] and retry, until the agent is cancelled or interrupted.
    pub(super) fn install_credentials_hold(&self, agent: &Agent, id: &str) {
        let (swarm, id) = (self.clone(), id.to_owned());
        agent
            .hooks()
            .add_callback_boxed(move |event: &mut AfterModelCallEvent| {
                let (swarm, id) = (swarm.clone(), id.clone());
                Box::pin(async move {
                    let Some(error) = event.error.clone() else {
                        swarm.credentials_back();
                        return Ok(());
                    };
                    if !is_credentials_failure(&error) {
                        return Ok(());
                    }
                    swarm.credentials_down(&id, &error);
                    let cancel = event.agent.cancel_token();
                    tokio::select! {
                        () = tokio::time::sleep(swarm.inner.config.credentials_poll) => {}
                        () = cancel.cancelled() => return Ok(()),
                        () = swarm.inner.root_cancel.cancelled() => return Ok(()),
                    }
                    event.retry = true;
                    Ok(())
                })
            });
    }

    /// A call failed on credentials: the first in an outage logs it and tells the user.
    fn credentials_down(&self, id: &str, error: &Error) {
        if std::mem::replace(&mut *self.inner.credentials_down.lock(), true) {
            return;
        }
        let error = crate::retry::chain(error);
        tracing::warn!(agent = %id, %error, "model credentials cannot be loaded; calls wait and retry");
        let text = format!(
            "Model calls are waiting: the provider's credentials cannot be loaded (an expired \
             session? run `mwinit` / `aws sso login` or whatever renews it). Every held call \
             retries each {}s and goes on by itself once they load. First error ({}): {error}",
            self.inner.config.credentials_poll.as_secs(),
            self.label(id)
        );
        let _ = self.post(CREDENTIALS_SENDER, USER, FYI, text);
    }

    /// A call succeeded: the outage, if any, is over.
    fn credentials_back(&self) {
        if std::mem::replace(&mut *self.inner.credentials_down.lock(), false) {
            tracing::info!("model credentials load again");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expired_sessions_are_credentials_failures_and_missing_config_is_not() {
        let failed = Error::model(
            "dispatch failure: other: an error occurred while loading credentials: Error \
             retrieving credentials: external process exited with code exit status: 1",
        );
        assert!(is_credentials_failure(&failed));
        assert!(is_credentials_failure(&Error::model(
            "ExpiredTokenException: The security token included in the request is expired"
        )));
        assert!(!is_credentials_failure(&Error::model(
            "No AWS credentials found (dispatch failure). Run `aws configure`."
        )));
        assert!(!is_credentials_failure(&Error::throttled("slow down")));
    }
}
