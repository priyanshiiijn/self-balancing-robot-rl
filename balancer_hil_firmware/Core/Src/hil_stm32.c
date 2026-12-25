/*
 * Nucleo-F446RE glue: USART2 (ST-LINK virtual COM port) with circular RX DMA + idle-line events.
 * Bytes are fed to the parser from the HAL callback; the controller runs in the main loop.
 */
#include "main.h"

#include "hil_core.h"
#include "hil_stm32.h"

#define RX_BUF_LEN       256
#define HIL_WATCHDOG_MS  250      /* no byte for this long while armed -> disarm, u = 0 */

extern UART_HandleTypeDef huart2;

static uint8_t rx_dma[RX_BUF_LEN];
static volatile uint16_t rx_old;
static volatile uint32_t last_rx_tick;
static uint8_t tx_buf[HIL_RESP_LEN];
static uint32_t tx_drops, led_div;

/* ---- port hooks ---- */
uint32_t hil_port_cycles(void) { return DWT->CYCCNT; }
uint32_t hil_port_lock(void)   { uint32_t p = __get_PRIMASK(); __disable_irq(); return p; }
void     hil_port_unlock(uint32_t s) { __set_PRIMASK(s); }

static void start_rx(void)
{
    rx_old = 0;
    HAL_UARTEx_ReceiveToIdle_DMA(&huart2, rx_dma, RX_BUF_LEN);
}

void Hil_Stm32_Init(void)
{
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;     /* cycle counter for compute timing */
    DWT->CYCCNT = 0;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    Hil_Init();
    last_rx_tick = HAL_GetTick();
    start_rx();
}

/* Size = current write position in the circular buffer (RX_BUF_LEN at the transfer-complete event) */
void HAL_UARTEx_RxEventCallback(UART_HandleTypeDef *huart, uint16_t Size)
{
    if (huart->Instance != USART2) return;
    last_rx_tick = HAL_GetTick();
    if (Size == rx_old) return;
    if (Size > rx_old) {
        for (uint16_t i = rx_old; i < Size; i++) Hil_Feed(rx_dma[i]);
    } else {                                            /* wrapped */
        for (uint16_t i = rx_old; i < RX_BUF_LEN; i++) Hil_Feed(rx_dma[i]);
        for (uint16_t i = 0; i < Size; i++) Hil_Feed(rx_dma[i]);
    }
    rx_old = (Size >= RX_BUF_LEN) ? 0 : Size;
}

void HAL_UART_ErrorCallback(UART_HandleTypeDef *huart)   /* overrun / noise / framing: restart RX */
{
    if (huart->Instance != USART2) return;
    HAL_UART_DMAStop(huart);
    start_rx();
}

void Hil_Stm32_Poll(void)
{
    const size_t n = Hil_Poll(tx_buf);
    if (n) {
        uint32_t t0 = HAL_GetTick();
        while (huart2.gState != HAL_UART_STATE_READY && HAL_GetTick() - t0 < 5) { }
        if (huart2.gState == HAL_UART_STATE_READY) HAL_UART_Transmit_DMA(&huart2, tx_buf, (uint16_t)n);
        else tx_drops++;                                /* host will retry */
        if (++led_div >= 100) { led_div = 0; HAL_GPIO_TogglePin(LD2_GPIO_Port, LD2_Pin); }
    }
    /* Read last_rx_tick BEFORE the clock and compare as signed: the RX interrupt can update last_rx_tick
     * between the two reads, and an unsigned "now - last" would then wrap to ~4e9 and trip the watchdog. */
    const uint32_t last = last_rx_tick;
    const uint32_t now = HAL_GetTick();
    if ((int32_t)(now - last) > HIL_WATCHDOG_MS) Hil_WatchdogExpire();
}
