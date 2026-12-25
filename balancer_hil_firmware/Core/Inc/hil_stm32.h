#pragma once
void Hil_Stm32_Init(void);   /* call once after the MX_*_Init() functions */
void Hil_Stm32_Poll(void);   /* call forever inside while (1)             */
