import { useEffect, useRef, useState } from 'react'
import './App.css'

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'

async function requestJson(path, options) {
  let response
  try {
    response = await fetch(`${API_BASE_URL}${path}`, options)
  } catch {
    throw new Error('Could not connect to the restaurant server.')
  }

  const data = await response.json()
  if (!response.ok) {
    throw new Error(data.detail || `Request failed (${response.status}).`)
  }
  return data
}

function App() {
  const [messages, setMessages] = useState([
    {
      role: 'assistant',
      content: 'Welcome! Tell me one dish and the quantity you would like.',
    },
  ])
  const [conversationId, setConversationId] = useState(null)
  const [draft, setDraft] = useState('')
  const [menu, setMenu] = useState([])
  const [order, setOrder] = useState(null)
  const [awaitingInput, setAwaitingInput] = useState(null)
  const [loading, setLoading] = useState(false)
  const [menuLoading, setMenuLoading] = useState(true)
  const [menuError, setMenuError] = useState('')
  const messagesEndRef = useRef(null)

  async function refreshMenu() {
    setMenuLoading(true)
    setMenuError('')
    try {
      const data = await requestJson('/menu')
      setMenu(data.items)
    } catch (error) {
      setMenuError(error.message)
    } finally {
      setMenuLoading(false)
    }
  }

  useEffect(() => {
    let active = true
    requestJson('/menu')
      .then((data) => {
        if (active) setMenu(data.items)
      })
      .catch((error) => {
        if (active) setMenuError(error.message)
      })
      .finally(() => {
        if (active) setMenuLoading(false)
      })

    return () => {
      active = false
    }
  }, [])

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  async function sendMessage(event) {
    event.preventDefault()
    const message = draft.trim()
    if (!message || loading) return

    setDraft('')
    setMessages((current) => [...current, { role: 'user', content: message }])
    setLoading(true)

    try {
      const data = await requestJson('/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message,
          ...(conversationId ? { conversation_id: conversationId } : {}),
        }),
      })

      setConversationId(data.conversation_id)
      setAwaitingInput(data.awaiting_input)
      setOrder(data.order)

      if (!data.responses.length) {
        throw new Error('The agent returned no response.')
      }
      setMessages((current) => [
        ...current,
        ...data.responses.map((content) => ({ role: 'assistant', content })),
      ])
      await refreshMenu()
    } catch (error) {
      setMessages((current) => [
        ...current,
        { role: 'error', content: error.message },
      ])
    } finally {
      setLoading(false)
    }
  }

  const placeholder =
    awaitingInput === 'partial_confirmation'
      ? 'Reply yes or no'
      : awaitingInput === 'order'
        ? 'Enter a new food order'
        : 'For example: 2 pizzas'

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Table & Thyme home">
          <span className="brand-mark" aria-hidden="true">T</span>
          <span>Table <em>&</em> Thyme</span>
        </a>
        <span className="service-status"><span /> Order assistant online</span>
      </header>

      <section className="welcome">
        <p className="eyebrow">YOUR NEIGHBORHOOD KITCHEN</p>
        <h1>Good food starts<br />with a little conversation.</h1>
        <p className="welcome-copy">
          Tell our kitchen what you’re craving. We’ll check what’s available
          and take it from there.
        </p>
      </section>

      <section className="workspace" aria-label="Restaurant ordering">
        <section className="chat-card" aria-label="Order chat">
          <div className="card-heading">
            <div>
              <p className="eyebrow">ORDERING ASSISTANT</p>
              <h2>Let’s get your order started</h2>
            </div>
            <span className="online-indicator" title="Online" />
          </div>

          <div className="conversation" aria-live="polite">
            {messages.map((message, index) => (
              <div
                className={`message-row ${message.role}`}
                key={`${message.role}-${index}`}
              >
                {message.role === 'assistant' && (
                  <span className="assistant-avatar" aria-hidden="true">T</span>
                )}
                <p
                  className="message-bubble"
                  role={message.role === 'error' ? 'alert' : undefined}
                >
                  {message.content}
                </p>
              </div>
            ))}
            {loading && (
              <div className="message-row assistant">
                <span className="assistant-avatar" aria-hidden="true">T</span>
                <p className="message-bubble loading-dots" aria-label="Thinking">
                  <span /><span /><span />
                </p>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>

          <form className="composer" onSubmit={sendMessage}>
            <label className="sr-only" htmlFor="chat-message">Your order</label>
            <input
              id="chat-message"
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              placeholder={placeholder}
              disabled={loading}
              maxLength={4000}
            />
            <button type="submit" disabled={loading || !draft.trim()}>
              {loading ? 'Sending…' : 'Send'}
              {!loading && <span aria-hidden="true">↗</span>}
            </button>
          </form>
          <p className="chat-hint">One dish per order · Stock can change while you chat</p>
        </section>

        <aside className="side-column">
          <section className="menu-card" aria-label="Restaurant menu">
            <div className="side-heading">
              <div>
                <p className="eyebrow">FRESH FROM THE KITCHEN</p>
                <h2>Today’s menu</h2>
              </div>
              <button
                className="refresh-button"
                type="button"
                onClick={refreshMenu}
                disabled={menuLoading}
                aria-label="Refresh menu"
              >
                ↻
              </button>
            </div>
            {menuLoading ? (
              <p className="muted">Checking today’s availability…</p>
            ) : menuError ? (
              <p className="inline-error" role="alert">{menuError}</p>
            ) : (
              <ul className="menu-list">
                {menu.map((item) => (
                  <li className="menu-item" key={item.dish}>
                    <div>
                      <span className="dish-name">{item.dish}</span>
                      <span className="dish-stock">
                        {item.available > 0
                          ? `${item.available} available`
                          : 'Sold out'}
                      </span>
                    </div>
                    <span className="dish-price">{item.price}</span>
                  </li>
                ))}
              </ul>
            )}
            {menuError && (
              <button className="text-button" type="button" onClick={refreshMenu}>
                Try again
              </button>
            )}
          </section>

          <section className="bill-card" aria-label="Order summary">
            <p className="eyebrow">YOUR ORDER</p>
            <h2>Order summary</h2>
            {order ? (
              <>
                <div className="bill-line">
                  <span>{order.quantity} × {order.dish}</span>
                  <span>{order.total}</span>
                </div>
                <div className="bill-total">
                  <span>Total</span>
                  <strong>{order.total}</strong>
                </div>
                <p className="bill-note">
                  Final total in the menu&apos;s price units
                </p>
              </>
            ) : (
              <p className="muted">Your confirmed order and total will appear here.</p>
            )}
          </section>

          <p className="kitchen-note">
            <span aria-hidden="true">✦</span>
            Made with care, served with a smile.
          </p>
        </aside>
      </section>
      <footer>TABLE & THYME <span>·</span> GOOD FOOD, GOOD COMPANY</footer>
    </main>
  )
}

export default App
