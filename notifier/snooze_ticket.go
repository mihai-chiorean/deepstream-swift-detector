// snooze_ticket.go — short-lived signed action tickets for the ntfy button.
//
// The "It's me — riding out" button URL travels through a public ntfy topic
// (ntfy.sh topics are world-readable). A REUSABLE capability token in that URL
// is therefore exposed to anyone who can read the topic, who could replay it to
// suppress alerts indefinitely. So instead of a static capability the notifier
// mints a fresh, short-lived HMAC-signed TICKET per push:
//
//	v1.<exp_unix>.<nonce_hex>.<hmac_hex>
//	hmac = HMAC-SHA256(secret, "v1." + exp + "." + nonce)
//
// The proxy verifies the signature + expiry before forwarding (see the mirror
// implementation in the optional dashboard proxy, not part of this repo). A ticket read off the
// public topic is useless after its short TTL — capping the exposure window to
// minutes rather than indefinitely. (Single-use — a used-nonce store — is the
// remaining hardening; expiry alone already closes the indefinite-replay hole.)
package main

import (
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"time"
)

// snoozeTicketTTL bounds how long a minted action ticket is valid. Short enough
// that an exposed ticket cannot extend suppression meaningfully, long enough
// that the owner can tap the push a few minutes after it arrives.
const snoozeTicketTTL = 10 * time.Minute

// mintSnoozeTicket returns a signed ticket valid for snoozeTicketTTL from now.
// secret must be non-empty; an empty secret yields "" (no ticket ⇒ no button
// that the proxy would accept). now is injectable for tests.
func mintSnoozeTicket(secret string, now time.Time) string {
	if secret == "" {
		return ""
	}
	exp := now.Add(snoozeTicketTTL).Unix()
	nonce := make([]byte, 8)
	if _, err := rand.Read(nonce); err != nil {
		// crypto/rand failure is catastrophic and unexpected; a ticket without a
		// nonce would be forgeable-adjacent, so emit nothing rather than a weak one.
		return ""
	}
	nonceHex := hex.EncodeToString(nonce)
	payload := fmt.Sprintf("v1.%d.%s", exp, nonceHex)
	return payload + "." + snoozeTicketMAC(secret, payload)
}

// snoozeTicketMAC computes the hex HMAC-SHA256 of payload under secret.
func snoozeTicketMAC(secret, payload string) string {
	m := hmac.New(sha256.New, []byte(secret))
	m.Write([]byte(payload))
	return hex.EncodeToString(m.Sum(nil))
}
